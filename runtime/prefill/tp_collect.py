"""Summarize one timed-prefill job: one row per (mode, workload cell). PhotonAudit, 12-09.

Speed: requests, output tokens, replay duration, output tokens/s, TTFT (mean, p50, p90), TPOT (mean), call latency
(request start to last token; mean, p90), prompt and cached prompt tokens.
Energy: GPU board energy over the replay window from NVML's cumulative counter (energy_mj), J per output token and
per uncached prompt token; mean board power. Only the GPU: the engine's power is not in these numbers.
Routing per cell (difference of the route snapshots around the cell): prefill/mixed steps and tokens, decode steps and
tokens, routed projection calls, engine service time (sum of the programmed waits, before the launch offset), engine
core time and weight bytes read from the engine's store; under mlpblock the MLP's engine time is all under gate_up.
vLLM's own timers per cell (difference of the Prometheus snapshots around the cell; each cell's replay also sends one
1-token warmup request first, which is in these numbers): mean prefill time per request (scheduled to first token),
mean queue time, mean prompt tokens computed in prefill (cache misses), preemptions, prefix-cache hit rate.
Usage: python3 tp_collect.py <job_dir> > summary.tsv
"""
import csv
import json
import statistics
import sys
from pathlib import Path


def pct(v, p):
    v = sorted(v)
    if not v:
        return float("nan")
    u = (len(v) - 1) * p
    i = int(u)
    return v[i] + (u - i) * (v[min(i + 1, len(v) - 1)] - v[i])


def energy(power_csv, t0, t1):
    pts = []
    with open(power_csv) as f:
        for r in csv.DictReader(f):
            try:
                pts.append((float(r["epoch_s"]), float(r["energy_mj"]), float(r["power_mw"])))
            except (ValueError, KeyError):
                pass
    inside = [p for p in pts if t0 <= p[0] <= t1]
    if len(inside) < 2:
        return float("nan"), float("nan")
    joules = (inside[-1][1] - inside[0][1]) / 1000.0
    watts = statistics.mean(p[2] for p in inside) / 1000.0
    return joules, watts


PROM = ("vllm:request_prefill_time_seconds_sum", "vllm:request_prefill_time_seconds_count",
        "vllm:request_queue_time_seconds_sum", "vllm:request_queue_time_seconds_count",
        "vllm:request_prefill_kv_computed_tokens_sum", "vllm:request_prefill_kv_computed_tokens_count",
        "vllm:num_preemptions_total", "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total")


def prom(path):
    vals = {}
    if not path.exists():
        return vals
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in PROM:
            try:
                vals[name] = vals.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return vals


def vllm_cell(d, cell_stem):
    tag = cell_stem.split("_", 1)[1]                       # swe_c8_k16_s6 -> c8_k16_s6
    b, a = prom(d / f"metrics_{tag}_before.txt"), prom(d / f"metrics_{tag}_after.txt")
    if not a:
        return ["nan"] * 6
    dv = {k: a.get(k, 0.0) - b.get(k, 0.0) for k in PROM}

    def mean(stem, scale=1.0):
        n = dv[f"vllm:{stem}_count"]
        return round(scale * dv[f"vllm:{stem}_sum"] / n, 3) if n else "nan"
    q = dv["vllm:prefix_cache_queries_total"]
    return [mean("request_prefill_time_seconds", 1000), mean("request_queue_time_seconds", 1000),
            mean("request_prefill_kv_computed_tokens"), int(dv["vllm:num_preemptions_total"]),
            round(dv["vllm:prefix_cache_hits_total"] / q, 4) if q else "nan",
            int(dv["vllm:request_prefill_time_seconds_count"])]


def route_cell(d, cell_stem):
    """Routing deltas over one cell from the route snapshots around it (cumulative counters of the worker)."""
    tag = cell_stem.split("_", 1)[1]
    fb, fa = d / f"route_{tag}_before.json", d / f"route_{tag}_after.json"
    if not fa.exists():
        return ["nan"] * 9
    a = json.loads(fa.read_text())
    b = json.loads(fb.read_text()) if fb.exists() else {}

    def dv(field, key=None):
        x, y = a.get(field, {}), b.get(field, {})
        if key is None:
            return sum(x.values()) - sum(y.values())
        return x.get(key, 0) - y.get(key, 0)
    routed = sum(v for k, v in a.get("counts", {}).items() if k.startswith("routed:")) - \
        sum(v for k, v in b.get("counts", {}).items() if k.startswith("routed:"))
    return [dv("counts", "prefill_or_mixed_steps"), dv("tokens", "prefill_or_mixed"), dv("counts", "decode_steps"),
            dv("tokens", "decode"), routed, round(dv("programmed_ns_by_group") / 1e6, 2),
            round(dv("core_ns_by_group") / 1e6, 2), round(dv("weight_bytes_by_group") / 1e9, 3),
            dv("counts", "over_maxm_calls")]


def main():
    job = Path(sys.argv[1])
    cols = ["mode_dir", "mode", "layout", "split", "service", "cell", "C", "K", "requests", "output_tokens", "duration_s",
            "output_tps", "ttft_mean_ms", "ttft_p50_ms", "ttft_p90_ms", "tpot_mean_ms", "call_mean_s", "call_p90_s",
            "prompt_tokens", "cached_tokens", "gpu_J", "gpu_W", "J_per_output_token", "J_per_uncached_prompt_token",
            "vllm_prefill_ms_mean", "vllm_queue_ms_mean", "vllm_prefill_computed_tokens_mean", "vllm_preemptions",
            "vllm_prefix_hit_rate", "vllm_requests", "prefill_steps", "prefill_tokens", "decode_steps", "decode_tokens",
            "routed_calls", "engine_service_ms", "engine_core_ms", "engine_weight_GB", "over_maxm_calls"]
    print("\t".join(cols))
    for d in sorted(p for p in job.iterdir() if p.is_dir() and (p / "launch.json").exists()):
        launch = json.loads((d / "launch.json").read_text())
        for cell in sorted(d.glob("*_c*_k*_s*.json")):
            if cell.name.startswith(("warmup", "route_")):
                continue
            c = json.loads(cell.read_text())
            recs = c["records"]
            calls = [x["end"] - x["start"] for x in recs]
            ttft = [x["ttft_ms"] for x in recs]
            prompt = sum(x["prompt"] for x in recs)
            cached = sum((x.get("cached_tokens") or 0) for x in recs)
            J, W = energy(d / "power.csv", c["start_epoch"], c["end_epoch"]) if (d / "power.csv").exists() \
                else (float("nan"), float("nan"))
            row = [d.name, launch.get("mode"), launch.get("layout", "rows"), launch.get("split"),
                   Path(launch.get("service") or "-").stem,
                   cell.stem, c["C"], c["K"], c["requests"], c["output_tokens"], round(c["duration_s"], 2),
                   round(c["output_tps"], 3), round(statistics.mean(ttft), 1), round(pct(ttft, .5), 1),
                   round(pct(ttft, .9), 1), round(c["mean_tpot_ms"], 3), round(statistics.mean(calls), 3),
                   round(pct(calls, .9), 3), prompt, cached, round(J, 1), round(W, 1),
                   round(J / max(1, c["output_tokens"]), 4), round(J / max(1, prompt - cached), 6),
                   *vllm_cell(d, cell.stem), *route_cell(d, cell.stem)]
            print("\t".join(str(v) for v in row))


if __name__ == "__main__":
    main()
