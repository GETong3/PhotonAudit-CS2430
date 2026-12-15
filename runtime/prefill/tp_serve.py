"""Start one loopback vLLM server for one timed-prefill mode, replay the trace, stop the server, check the routing.

The replay runs one workload cell at a time. Before and after each cell the server's Prometheus metrics
(metrics_<cell>_before.txt / _after.txt) and the plugin's routing status (route_<cell>_before.json / _after.json, which
the worker rewrites once a second) are saved, so tp_collect.py can report per-cell vLLM request timers (prefill time,
queue time, prefill tokens computed), preemptions, prefix-cache hits, and the engine's time and weight reads.

Every mode uses the
same server flags (FP8, prefix caching, 2048-token chunks, synchronous scheduling, full CUDA graphs for decode only,
the same KV bytes), so modes differ only in the plugin's routing.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen


def job_gpu_uuid():
    """UUID of this job's GPU, for the power logger. The container runs with --cleanenv, so CUDA_VISIBLE_DEVICES is not
    set inside it; vLLM then uses the only device it can see, and the logger must be pointed at that same device."""
    import pynvml as nv
    nv.nvmlInit()
    try:
        uuids = [nv.nvmlDeviceGetUUID(nv.nvmlDeviceGetHandleByIndex(i)) for i in range(nv.nvmlDeviceGetCount())]
    finally:
        nv.nvmlShutdown()
    uuids = [u.decode() if isinstance(u, bytes) else u for u in uuids]
    want = os.environ.get("PA_GPU_UUID", "")
    if len(uuids) != 1 or (want and uuids[0] != want):
        raise RuntimeError(f"expected exactly the job's GPU in the container; NVML sees {uuids}, job GPU {want or '?'}")
    return uuids[0]


def power_rows(path):
    try:
        with path.open() as f:
            return sum(1 for _ in f) - 1
    except OSError:
        return 0


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=40)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)


def snapshot(url, out, tag, when):
    if when == "after":
        time.sleep(1.5)                                 # the worker writes its routing status once a second
    try:
        with urlopen(url + "/metrics", timeout=20) as r:
            (out / f"metrics_{tag}_{when}.txt").write_bytes(r.read())
    except OSError as e:
        print("metrics snapshot failed:", tag, when, repr(e)[:200], flush=True)
    routes = sorted(out.glob("route_[0-9]*.json"), key=lambda f: f.stat().st_size, reverse=True)
    if routes:
        shutil.copyfile(routes[0], out / f"route_{tag}_{when}.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--grid", required=True)
    p.add_argument("--kv-bytes", type=int, required=True)
    p.add_argument("--max-model-len", type=int, required=True)
    p.add_argument("--agentx-dir")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    out = Path(os.environ["PA_RESULT_DIR"])
    src = Path(__file__).resolve().parent
    mode = os.environ.get("PA_TP_MODE", "stock")
    graphs = os.environ.get("PA_TP_GRAPHS", "0") == "1"
    cc_default = os.environ.get("PA_TP_CC") == "default"     # reference: vLLM's own defaults (torch.compile + graphs)
    if graphs and cc_default:
        raise ValueError("PA_TP_GRAPHS and PA_TP_CC=default are different settings; choose one")
    nseq = 4 if a.dry else max(int(c.split(":")[0]) for c in a.grid.split(","))
    cc = dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=list(range(1, nseq + 1)))
    if graphs:
        # Prefill and mixed batches in breakable piecewise CUDA graphs (no torch.compile: the same eager kernels,
        # with attention and the KV-cache write run eagerly between graph segments). Every batch up to the
        # 2048-token chunk has a graph: padded to the next of these sizes (at most 16 tokens of padding up to 512,
        # 64 above). Decode keeps the same FULL graphs as the eager modes.
        sizes = sorted(set(range(1, nseq + 1)) | set(range(16, 513, 16)) | set(range(576, 2049, 64)))
        cc = dict(mode=0, cudagraph_mode="FULL_AND_PIECEWISE", cudagraph_capture_sizes=sizes)
    port = 20000 + int(os.environ["PA_JOB_ID"]) % 20000
    url = f"http://127.0.0.1:{port}"
    cmd = [shutil.which("vllm"), "serve", a.checkpoint, "--host", "127.0.0.1", "--port", str(port),
           "--served-model-name", "qwen", "--dtype", "bfloat16", "--quantization", "fp8",
           "--max-model-len", str(a.max_model_len), "--max-num-seqs", str(nseq),
           "--max-num-batched-tokens", "2048", "--enable-prefix-caching", "--enable-prompt-tokens-details",
           "--seed", "29", "--no-async-scheduling",
           "--compilation-config", json.dumps(cc, separators=(",", ":")),
           "--kv-cache-memory-bytes", str(a.kv_bytes)]
    if cc_default:
        # vLLM 0.31 defaults: torch.compile (Inductor) and FULL_AND_PIECEWISE graphs up to min(2 x max_num_seqs, 512)
        # tokens, so most prefill steps run compiled but outside a graph. Every other flag as in the other modes.
        i = cmd.index("--compilation-config")
        del cmd[i:i + 2]
    if a.agentx_dir:
        hf = {"max_position_embeddings": 131072,
              "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}
        cmd += ["--hf-overrides", json.dumps(hf, separators=(",", ":"))]
    gpu_uuid = job_gpu_uuid()
    senv = dict(os.environ)
    if graphs:
        senv["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
    (out / "launch.json").write_text(json.dumps(dict(cmd=cmd, mode=mode, graphs=graphs,
                                                     compilation=("vllm-default" if cc_default else
                                                                  "breakable-piecewise-graphs" if graphs else "eager-prefill"),
                                                     plugins=os.environ.get("VLLM_PLUGINS"),
                                                     gpu_uuid=gpu_uuid,
                                                     split=os.environ.get("PA_TP_SPLIT"),
                                                     layout=os.environ.get("PA_TP_LAYOUT", "rows"),
                                                     service=os.environ.get("PA_TP_SERVICE")), indent=1))
    server = power = None
    try:
        with (out / "server.log").open("w") as log, (out / "power_logger.log").open("w") as plog:
            server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                      env=senv)
            power = subprocess.Popen([sys.executable, str(src / "powerlog.py"), str(out / "power.csv")],
                                     stdout=plog, stderr=subprocess.STDOUT, start_new_session=True,
                                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuid))
            until = time.monotonic() + 1800
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"vLLM exited {server.returncode}; see {out}/server.log")
                if time.monotonic() > until:
                    raise TimeoutError("vLLM startup")
                try:
                    with urlopen(url + "/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            if power.poll() is not None or power_rows(out / "power.csv") < 2:     # fail before the replay, not after
                raise RuntimeError("GPU power logger is not running; see " + str(out / "power_logger.log"))
            (out / "server_ready_epoch.txt").write_text(f"{time.time()}\n")
            for cell in a.grid.split(","):
                tag = "c{}_k{}_s{}".format(*cell.split(":"))
                snapshot(url, out, tag, "before")
                rc = [sys.executable, str(src / "replay.py"), "--endpoint", url, "--trace", a.trace,
                      "--output", str(out), "--grid", cell]
                if a.dry:
                    rc.append("--dry")
                if a.agentx_dir:
                    rc += ["--agentx-dir", a.agentx_dir]
                subprocess.run(rc, check=True)
                snapshot(url, out, tag, "after")
            time.sleep(3)                                  # let the worker write its last routing status
            if power.poll() is not None or power_rows(out / "power.csv") < 2:
                raise RuntimeError("GPU power logger stopped during the replay; see " + str(out / "power_logger.log"))
    finally:
        stop(server)
        stop(power)
    if graphs:
        slog = (out / "server.log").read_text(errors="replace")
        if "PIECEWISE" not in slog:
            raise RuntimeError("graph mode: no PIECEWISE graph capture in server.log")
    if mode == "stock":
        print("VALIDATED stock" + (" graphs" if graphs else " vllm-default" if cc_default else ""), out, flush=True)
        return
    routes = [json.loads(f.read_text()) for f in out.glob("route_[0-9]*.json")]
    if not routes:
        raise RuntimeError("no routing evidence from the worker")
    r = max(routes, key=lambda x: sum(x["counts"].values()))
    layers = r["layers"]
    nl = json.loads((Path(a.checkpoint) / "config.json").read_text())["num_hidden_layers"]
    if mode != "native":
        if len(layers) != 4 * nl:
            raise RuntimeError(f"expected {4 * nl} intercepted projections, got {len(layers)}")
        routed = sum(v for k, v in r["counts"].items() if k.startswith("routed:"))
        if routed == 0:
            raise RuntimeError("no prefill projection was routed")
        if graphs and (not r["counts"].get("graph_replays") or r["counts"].get("graph_replays_without_prefill")):
            raise RuntimeError(f"graph mode: replays {r['counts'].get('graph_replays')}, without prefill "
                               f"{r['counts'].get('graph_replays_without_prefill')}")
        if not a.dry:
            gname = (out.parent / "gpu.csv").read_text() if (out.parent / "gpu.csv").exists() else ""
            if ("H100" in gname or "H200" in gname) and any("Cutlass" not in v for v in layers.values()):
                raise RuntimeError("Hopper run used a non-CUTLASS FP8 kernel")
        if mode in ("head", "headtick"):          # 12-12: every layer's attention of every prefill step was split
            steps = r["counts"].get("prefill_or_mixed_steps", 0)
            if steps == 0 or r["counts"].get("routed:attn", 0) != nl * steps:
                raise RuntimeError(f"head split: {r['counts'].get('routed:attn')} routed attention calls for {steps} "
                                   f"prefill steps x {nl} layers")
            sc = r.get("seq_check", {})
            if not sc.get("done") or sc.get("ok") != sc.get("done"):
                raise RuntimeError(f"head split: CPU request state does not match the attention metadata: {sc}")
        if mode in ("size", "sizetick") and any(r.get("size_rule", {}).values()):
            if not any(k.startswith("engine_only:") for k in r["counts"]):
                raise RuntimeError("size rule: no call went to the engine alone although the rule has such sizes")
    print("VALIDATED", mode, out, json.dumps(r["counts"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
