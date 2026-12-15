"""Run one matched H200 comparison on a local allocation. Print the plan by default."""
import argparse
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

SOURCE = Path(__file__).resolve().parents[1] / "runtime" / "prefill"


BASIC = ("stock", "split", "head", "headtick")
EXTENDED = ("stock", "split", "gpu0", "size", "head", "head_zero", "headtick")


def steps(model, trace, out, job, grid="1:16:6", agentx=None, full=False):
    """Yield (extra environment, command, optional stdout path) in dependency order."""
    python = sys.executable
    service, ctrl = out / "svc_o15s.json", out / "timer.json"
    calib = out / "calib"
    yield {}, [python, SOURCE / "wait_controls.py", "--output", ctrl], None
    yield {}, [python, SOURCE / "tp_service.py", "write", "o15s"], service
    yield {}, [python, SOURCE / "tp_calibrate.py", "--config", model / "config.json",
               "--out", calib, "--size-rule", "--heads", "--service", service], None
    extra = ["--agentx-dir", agentx] if agentx else []
    for tag in EXTENDED if full else BASIC:
        mode = "head" if tag == "head_zero" else tag
        env = dict(PA_TP_MODE=mode, PA_TP_GRAPHS="1", PA_JOB_ID=str(job),
                   PA_RESULT_DIR=str(out / tag), VLLM_PLUGINS="no_custom_plugin")
        if mode != "stock":
            env.update(VLLM_PLUGINS="tp_plugin", PA_TP_LAYOUT="mlpblock",
                       PA_TP_SPLIT=str(calib / "split_o15s_mlpblock.json"),
                       PA_TP_SERVICE=str(service), PA_TP_WAIT_CONTROL=str(ctrl))
        if mode in ("head", "headtick"):
            env["PA_TP_HEADS"] = "0" if tag == "head_zero" else str(calib / "heads_o15s.json")
        if mode == "gpu0":
            env["PA_TP_SPLIT"] = "0"
        if mode == "size":
            env["PA_TP_SIZE"] = str(calib / "size_o15s_mlpblock.json")
        yield env, [python, SOURCE / "tp_serve.py", "--checkpoint", model,
                    "--trace", trace, "--grid", grid, "--kv-bytes", str((64 if agentx else 48) * 2**30),
                    "--max-model-len", "131072" if agentx else "24576", *extra], None
    yield {}, [python, SOURCE / "tp_collect.py", out], out / "summary.tsv"


def check_hopper(out):
    """Use the calibration device to enable the server's per-layer kernel check."""
    with (out / "calib" / "calib_gpu.tsv").open(encoding="utf-8") as f:
        header = f.readline().strip()
    name, sep, kernel = header.removeprefix("# gpu=").partition(" kernel=")
    if not header.startswith("# gpu=") or "H200" not in name or not sep or kernel != "fp8_cutlass":
        raise RuntimeError(f"Expected H200 with CUTLASS FP8 calibration, got {header!r}")
    (out / "gpu.csv").write_text(f"name\n{name}\n", encoding="utf-8")


def check_cells(out, grid, name, arms):
    """Demand identical tokenized prompts, requested work and tool waits across arms."""
    manifest = {}
    for cell in grid.split(","):
        clients, calls, seed = map(int, cell.split(":"))
        filename = f"{name}_c{clients}_k{calls}_s{seed}.json"
        for arm in arms:
            row = json.loads((out / arm / filename).read_text(encoding="utf-8"))
            if row["dry"] or row["requests"] != clients * calls or not row["trace_hash"]:
                raise RuntimeError(f"Incomplete replay: {arm}/{filename}")
            signature = {k: row[k] for k in ("trace_hash", "requests", "prompt_tokens", "output_tokens")}
            if manifest.setdefault(filename, signature) != signature:
                raise RuntimeError(f"Unequal work: {arm}/{filename}")
    (out / "paired.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Local Qwen3-8B or Qwen3-32B BF16 directory")
    p.add_argument("--trace", type=Path, required=True, help="Local SWE trace, one session per line")
    p.add_argument("--out", type=Path, required=True, help="New directory for this job")
    p.add_argument("--job", type=int, default=os.getpid(), help="Select a loopback port for the server")
    p.add_argument("--agentx-dir", type=Path, help="Use AgentX for measurement and SWE for warm-up")
    p.add_argument("--grid", help="Comma-separated clients:calls:seed cells")
    p.add_argument("--full", action="store_true", help="Add engine-only, size-aware and zero-GPU-head controls")
    p.add_argument("--run", action="store_true", help="Execute on a single visible H200 instead of printing the plan")
    args = p.parse_args()
    model, trace, out = (f.resolve() for f in (args.checkpoint, args.trace, args.out))
    agentx = args.agentx_dir.resolve() if args.agentx_dir else None
    grid = args.grid or ("32:4:1" if agentx else "1:16:6")
    cells = grid.split(",")
    for cell in cells:
        parts = cell.split(":")
        if len(parts) != 3 or not all(x.isdecimal() and str(int(x)) == x for x in parts):
            p.error("Specify clients:calls:seed using whole numbers.")
        if int(parts[0]) < 1 or int(parts[1]) < 1 or len(set(cells)) != len(cells):
            p.error("Use distinct cells with positive client and call counts.")
        if args.run and agentx and not (agentx / f"agentx_c{parts[0]}_k48_s{parts[2]}.jsonl").is_file():
            p.error(f"Missing AgentX session file for {cell}.")
    if args.run:
        if platform.system() != "Linux" or not (model / "config.json").is_file() or not trace.is_file():
            p.error("Use Linux, a local checkpoint and an existing SWE trace.")
        if any(key.startswith("PA_TP_") for key in os.environ):
            p.error("Start with a clean PA_TP_ environment.")
        out.mkdir(parents=True, exist_ok=False)
    common = dict(PYTHONPATH=str(SOURCE), VLLM_USE_V2_MODEL_RUNNER="1", HF_HUB_OFFLINE="1")
    print("Environment", common, flush=True)
    for delta, cmd, capture in steps(model, trace, out, args.job, grid, agentx, args.full):
        if delta:
            print("Mode", delta, flush=True)
        print(shlex.join([str(x) for x in cmd]), ">" + str(capture) if capture else "", flush=True)
        if not args.run:
            continue
        if cmd[1].name == "tp_collect.py":
            check_cells(out, grid, "agentx" if agentx else "swe", EXTENDED if args.full else BASIC)
        if "PA_RESULT_DIR" in delta:
            Path(delta["PA_RESULT_DIR"]).mkdir()
        env = dict(os.environ, **common, **delta)
        if capture:
            with capture.open("xb") as output:
                subprocess.run(cmd, env=env, stdout=output, check=True)
        else:
            subprocess.run(cmd, env=env, check=True)
        if cmd[1].name == "tp_calibrate.py":
            check_hopper(out)


if __name__ == "__main__":
    main()
