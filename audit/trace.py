"""Rebuild the H200 comparison from individual requests and vLLM counter windows."""
from collections import defaultdict
from statistics import mean, median

from .common import close, index, require, rows
from runtime.prefill.tp_collect import pct


def reconstruct(jobs, windows, requests):
    """Use order within a client. A client can start a second session at turn zero."""
    catalog = index(windows, "job", "C", "arm")
    require(set(catalog) == set(index(jobs, "job", "C", "arm")), "Different replay windows")
    grouped = defaultdict(dict)
    for row in requests:
        key = int(row["client"]), int(row["ordinal"])
        batch = grouped[row["run"]]
        require(key not in batch, "Duplicate request")
        batch[key] = {k: int(v) for k, v in row.items()}
    run_keys = index(windows, "run")
    require(set(grouped) == {key[0] for key in run_keys}, "Missing request window")

    results, matched, focus = [], {}, {}
    for summary in jobs:
        job, c, arm = (summary[k] for k in ("job", "C", "arm"))
        win = catalog[job, c, arm]
        m, n = int(c), int(summary["K"])
        batch = grouped[win["run"]]
        order = [(i, j) for i in range(m) for j in range(n)]
        require(set(batch) == set(order), "Incomplete sequence")
        ends, ttft, calls = {}, [], []
        for i, j in order:
            q = batch[i, j]
            identity = win["trace"], q["prompt"], q["output"], q["delay_us"]
            require(identity == matched.setdefault((job, c, i, j), identity), "Changed request")
            a, b, z = q["start_ns"], q["first_ns"], q["end_ns"]
            require(ends.get(i, 0) <= a <= b <= z <= int(win["elapsed_ns"]), "Invalid event order")
            require(0 <= q["cached"] <= q["prompt"] and q["output"] > 0, "Invalid token count")
            ends[i] = z
            ttft.append((b - a) / 1e6)
            calls.append((z - a) / 1e9)

        count = int(win["queue_n1"]) - int(win["queue_n0"])
        require(count == m * n + 1, "Expected one warm-up in the server counters")
        total = sum(q["output"] for q in batch.values())
        seconds = int(win["elapsed_ns"]) / 1e9
        queue = (int(win["queue_sum1_us"]) - int(win["queue_sum0_us"])) / count / 1000
        observed = dict(requests=len(batch), output_tokens=total, vllm_requests=count,
                        prompt_tokens=sum(q["prompt"] for q in batch.values()),
                        cached_tokens=sum(q["cached"] for q in batch.values()),
                        duration_s=seconds, output_tps=total/seconds, ttft_mean_ms=mean(ttft),
                        ttft_p50_ms=median(ttft), ttft_p90_ms=pct(ttft, .9),
                        call_mean_s=mean(calls), call_p90_s=pct(calls, .9), vllm_queue_ms_mean=queue)
        precision = dict(duration_s=2, output_tps=3, ttft_mean_ms=1, ttft_p50_ms=1,
                         ttft_p90_ms=1, call_mean_s=3, call_p90_s=3, vllm_queue_ms_mean=3)
        restored = summary.copy()
        for key, value in observed.items():
            if key in precision:
                digits = precision[key]
                # Event times use ns and the queue counters use us.
                tolerance = 0.5 * 10**(-digits) + (0.0001 if key.endswith("_ms") else 0.0000001)
                close(value, summary[key], tolerance)
                restored[key] = str(round(value, digits))
            else:
                require(value == int(summary[key]), "Wrong total for " + key)
                restored[key] = str(value)
        results.append(restored)
        if (summary["model"], summary["workload"], c) == ("32B", "agentx", "32"):
            focus[arm] = ttft

    changes = []
    for mode in ("native", "split"):
        require(mode in focus and "heads" in focus, "Missing 32B AgentX control")
        saved = [(a - b)/1000 for a, b in zip(focus[mode], focus["heads"], strict=True)]
        changes.append(dict(reference=mode, pairs=len(saved), sooner=sum(t > 0 for t in saved),
                            median_saved_s=median(saved), p90_before_s=pct(focus[mode], .90)/1000,
                            p90_heads_s=pct(focus["heads"], .90)/1000))
    return results, changes


def power():
    """One-second bins, with the cumulative energy since the first in-window NVML sample."""
    bins = defaultdict(list)
    for point in rows("prefill/h200_power"):
        bins[point["arm"]].append(point)
    require(set(bins) == {"native", "split", "heads", "tick"}, "Missing power trace")
    for job in rows("prefill/jobs"):
        if job["job"] != "1879185" or job["arm"] not in bins:
            continue
        trace = bins[job["arm"]]
        require(all(int(r["bin_s"]) == i and int(r["n"]) > 0 for i, r in enumerate(trace)),
                "Missing power bin")
        require(all(int(v["delta_mj"]) >= int(u["delta_mj"]) for u, v in zip(trace, trace[1:])),
                "Energy counter moved backwards")
        close(int(trace[-1]["delta_mj"])/1000, job["gpu_J"], .0501)
        watts = sum(int(q["mean_mw"]) * int(q["n"]) for q in trace) / sum(int(q["n"]) for q in trace)
        close(watts/1000, job["gpu_W"], .051)
    return bins


def load():
    return reconstruct(rows("prefill/jobs"), rows("prefill/windows"), rows("prefill/requests"))


def study():
    jobs, contrasts = load()
    return dict(windows=len(jobs), observations=sum(int(x["requests"]) for x in jobs),
                contrasts=contrasts, samples=sum(int(q["n"]) for tt in power().values() for q in tt))


def report(result):
    print("H200 records | five jobs | time to first token")
    print(f"Rebuilt {result['windows']} runs from {result['observations']:,} requests.")
    print("32B AgentX, 32 clients. Pair each client's calls in launch order.")
    print("Reference   Heads sooner    Median saved      p90 before -> Heads")
    for row in result["contrasts"]:
        fraction = f"{row['sooner']}/{row['pairs']}"
        print(f"{row['reference']:10s}  {fraction:>12s}    {row['median_saved_s']:10.2f} s    "
              f"{row['p90_before_s']:7.2f} -> {row['p90_heads_s']:7.2f} s")
    print(f"Checked energy and average power against {result['samples']:,} board samples.")
