"""Does the gain require a second weight port? Isolate this in the split model."""
from statistics import mean
from .common import close, index, paired, require, rows


def read_floor(records):
    """Hold 30% of the output on the GPU and keep attention there.

    TPm15n floors each call by the time to read all weights on one H200.
    This caps the combined weight rate. It does not halve the GPU bandwidth.
    """
    cells = []
    key = ("model", "workload", "C")
    for base, run in paired(records, key, "system", "TPs", ("K", "seed", "calls")):
        # Inputs and ratios were rounded independently in the team output.
        tps = float(run["output_tps"]) / float(base["output_tps"])
        first = float(run["ttft_ms"]) / float(base["ttft_ms"])
        close(tps, run["r_output_tps"], 0.001)
        close(first, run["r_ttft"], 0.001)
        cells.append(dict(model=run["model"], workload=run["workload"], C=int(run["C"]),
                          system=run["system"], tps_ratio=tps, ttft_ratio=first))
    return cells


def prompt_scores():
    """Recover integer counts before pooling the repeated runs."""
    trials = rows("quality/prompt_tasks")
    out = []
    for model in ("8B", "32B"):
        for arm in ("FP8_prompt", "noise_low", "noise_main"):
            runs = [z for z in trials if (z["model"], z["prompt"]) == (model, arm)]
            require(runs, f"No runs for {model} {arm}")
            summary = dict(model=model, prompt=arm)
            for field, count in (("gsm8k_pct", 1319), ("ifeval_strict_pct", 541)):
                tested = [z for z in runs if z[field] != ""]
                require(tested, f"No scores for {model} {arm} {field}")
                summary[field.removesuffix("_pct") + "_runs"] = len(tested)
                passes = [round(float(z[field]) * count / 100) for z in tested]
                for run, number in zip(tested, passes):
                    close(number * 100 / count, run[field], 0.0051)
                summary[field] = 100 * mean(passes) / count
            out.append(summary)
    return out


def study():
    projection = rows("systems/projection")
    layer = index(projection, "model", "M", "system")
    split = read_floor(rows("systems/fixed_split"))
    require(len(split) == 12 * 12, "Incomplete systems ablation")
    pairs = rows("systems/validation")
    validation = [z for z in pairs if z["sim_row"] == "rm"]
    require(len(validation) == 11, "Missing native replay checks")
    index(validation, "model", "wl", "C", "K", "seed")
    checks = []
    for z in validation:
        for key in ("tps", "ttft_ms", "tpot_ms"):
            ratio = float(z["real_" + key]) / float(z["sim_" + key])
            close(ratio, z[key.split("_")[0] + "_x"], 0.002)
        checks.append(dict(model=z["model"], workload=z["wl"], C=int(z["C"]),
                           rate_ratio=float(z["tps_x"]), ttft_ratio=float(z["ttft_x"])))
    projection_times = []
    for m in (1, 16, 32, 64, 256, 512, 1024, 2048):
        def latency(system):
            return float(layer["32B", str(m), system]["projection_us"])
        base = latency("TPs")
        limited = latency("TPm15n")
        require(limited >= latency("TPm15"), "Read-time floor sped up a call")
        projection_times.append(dict(rows=m, gpu_us=base, split_us=latency("TPm15"),
                                     capped_us=limited, digital_us=latency("TPms4"),
                                     capped_speed=base / limited))
    shard = rows("quality/shard_check")
    require(len(index(shard, "shard", "baseline")) == 4, "Missing D1 audit")
    return dict(projection=projection_times, split=split, validation=checks,
                tasks=prompt_scores(), shard=shard)


def report(result):
    print("Modeled 32B projections + SiLU | microseconds per layer | GPU attention")
    print("  Rows    Native      Split   Read cap    Digital   Native / capped")
    for z in result["projection"]:
        print(f"  {z['rows']:4d} {z['gpu_us']:9.1f} {z['split_us']:10.1f} {z['capped_us']:10.1f}"
              f" {z['digital_us']:10.1f} {z['capped_speed']:14.2f}x")
    rates = [v["rate_ratio"] for v in result["validation"]]
    print(f"Native rate / simulator across {len(rates)} eager checks: {min(rates):.3f} to {max(rates):.3f}")
    for z in result["shard"]:
        if z["baseline"] == "pf8only":
            print(f"32B D1 {z['shard']} | same action: {100 * float(z['share']):.2f}%"
                  f" vs FP8 prefill: {100 * float(z['diff_vs_floor']):+.2f} points")
