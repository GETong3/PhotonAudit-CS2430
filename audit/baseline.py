"""Reconstruct GPU arithmetic intensity and the independent receiver screens."""
from collections import Counter
from math import isfinite
from statistics import median, pstdev

from .common import index, require, rows

PEAK_TB_S = 1.792  # RTX 5090 nominal GDDR7 data rate, decimal units


def kernel_points(records, runs):
    """BF16 compulsory bytes. A point is a projection invocation, not a unique shape."""
    lookup = index(runs, "run")
    index(runs, "run_id")
    index(runs, "model", "bucket")
    require(set(lookup) == {(r["run"],) for r in records}, "Unknown or missing kernel run")
    index(records, "run", "phase", "layer", "projection")
    points = []
    for row in records:
        m, k, n = (int(row[key]) for key in ("M", "K", "N"))
        us = float(row["median_us"])
        require(min(m, k, n) > 0 and us > 0 and isfinite(us), "Invalid measured projection")
        phase = row["phase"]
        require(phase in ("prefill", "decode"), "Unknown phase")
        require(int(row["samples"]) == (1 if phase == "prefill" else 15), "Unexpected sample count")
        work = 2 * m * k * n
        size = 2 * (m * k + k * n + m * n)
        source = lookup[row["run"],]
        batch, context = (int(v[1:]) for v in source["bucket"].split("/"))
        prompt = phase == "prefill" and row["projection"] != "lm_head"
        require(m == batch * (context if prompt else 1), "M does not match run, phase and projection")
        points.append(dict(model=source["model"], phase=phase, run=source["run"],
                           layer=row["layer"], projection=row["projection"],
                           M=m, K=k, N=n, median_us=us, flop_per_byte=work / size,
                           tflop_s=work / (us * 1e6)))
    return points


def phase_summary(points):
    require(Counter(p["phase"] for p in points) == {"decode": 1803, "prefill": 1803},
            "Expected the two complete kernel populations")
    fastest = max(p["tflop_s"] for p in points)
    ridge = fastest / PEAK_TB_S
    output = []
    for phase in ("decode", "prefill"):
        group = [p for p in points if p["phase"] == phase]
        output.append(dict(phase=phase, records=len(group),
                           median_flop_per_byte=median(p["flop_per_byte"] for p in group),
                           median_tflop_s=median(p["tflop_s"] for p in group),
                           below_ridge=sum(p["flop_per_byte"] < ridge for p in group)))
    return dict(sample_max_tflop_s=fastest, ridge_flop_per_byte=ridge,
                shapes=len({(p["M"], p["K"], p["N"]) for p in points}), phases=output)


def analog(sweep, confirmed):
    """Development NMSE and independent confirmation use different drive limits."""
    train = index(sweep, "arch", "rate_GBd")
    choice = index(confirmed, "arch")
    require(set(choice) == {("L16",), ("P256",)}, "Both receiver designs required")
    require({key[0] for key in train} == {"L16", "P256"}, "Unexpected receiver sweep")
    output = []
    for (arch,), selected in sorted(choice.items()):
        # Walk up from the low-rate end, then leave one tested setting in reserve.
        grid = sorted((int(k[1]), float(v["worst_seed_RMS_pct"])) for k, v in train.items()
                      if k[0] == arch)
        passing = []
        for rate, error in grid:
            require(rate > 0 and isfinite(error) and error > 0, "Invalid development point")
            if error > 1.6:
                break
            passing.append(rate)
        require(len(passing) >= 2, "Need a passing clock and a reserve point")
        speed = str(passing[-2])
        require(selected["rate_GBd"] == speed, "Held-out clock does not match the guarded sweep")
        dev = float(train[arch, speed]["worst_seed_RMS_pct"])
        held = float(selected["worst_seed_RMS_pct"])
        require(0 < dev <= 1.6 and 0 < held <= 1.6, "Choice misses the RMS guard")
        output.append(dict(arch=arch, GBd=int(speed), guard_edge_GBd=passing[-1],
                           development_nmse=(dev / 100) ** 2,
                           held_out_pooled_rms_pct=float(selected["full_emitted_RMS_pct"]),
                           held_out_worst_rms_pct=held,
                           avoided_V_MAC_fraction=float(selected["net_full_V_nominal_MAC_avoid_fraction"])))
    return output


def protected_clock(records):
    """Keep a 10% clock reserve from the screened limit and a 0.35 half-eye."""
    index(records, "response", "rate_GBd")
    require({row["response"] for row in records} == {"native", "flat"}, "Missing response control")
    eligible = []
    for response in ("native", "flat"):
        passing = []
        for row in records:
            if row["response"] != response:
                continue
            peak, drive, margin = (float(row[k]) for k in ("peak_mA", "driver_V", "worst_margin"))
            require(all(isfinite(x) for x in (peak, drive, margin)) and min(peak, drive) > 0,
                    "Invalid detector or drive measurement")
            if (int(row["wrong"]) == int(row["hits"]) == 0 and peak <= 2.997
                    and drive <= 1.25 and margin >= 0.20):
                passing.append((int(row["rate_GBd"]), margin))
        if passing:
            limit = max(rate for rate, _ in passing)
            for rate, margin in passing:
                if margin >= 0.35 and rate <= min(300, 0.9 * limit):
                    eligible.append((rate, response, limit))
    require(eligible, "No rate passes the clock reserve")
    # Prefer the unmodified response if both designs attain the same guarded rate.
    rate, response, limit = max(eligible, key=lambda p: (p[0], p[1] == "native"))
    margins = {x["response"]: float(x["worst_margin"]) for x in records if int(x["rate_GBd"]) == rate}
    require(set(margins) == {"native", "flat"}, "Missing response control")
    slots = 10 * 8 + 6 * 2 + 32
    return dict(response=response, screen_GBd=limit, protected_GBd=rate, half_eye=margins,
                slots=slots, cell_Gword_s=rate / slots)


def dot_error(records):
    """The same input and weight row appear once at each of the two powers."""
    require(set(index(records, "index")) == {(str(i),) for i in range(4096)}, "Unpaired power sweep")
    result = []
    for mw in (29, 58):
        # Unit-normalized outputs span [-1, +1]. Express residuals as percent of full span.
        err = [50 * (float(r[f"sim_{mw}mW"]) - float(r["ideal"])) for r in records]
        require(all(isfinite(e) for e in err), "Invalid dot product")
        result.append(dict(power_mW=mw, dots=len(err), sigma_pct_span=pstdev(err)))
    return result


def study():
    points = kernel_points(rows("baseline/graph_kernels"), rows("baseline/graph_runs"))
    return dict(**phase_summary(points), points=points,
                analog=analog(rows("baseline/analog_sweep"), rows("baseline/analog_selected")),
                protected=protected_clock(rows("baseline/digits")), power=dot_error(rows("baseline/power")))


def report(result):
    print("RTX 5090 | BF16 graph kernels | byte counts from shapes")
    for p in result["phases"]:
        print(f"  {p['phase']:7s} {p['records']} timings, median {p['median_flop_per_byte']:.2f} FLOP/B, "
              f"{p['median_tflop_s']:.2f} TFLOP/s")
    print(f"  {result['shapes']} shapes, sample maximum {result['sample_max_tflop_s']:.2f} TFLOP/s")
    print("Optical simulation | Llama-8B first V projection | 16 of 1,024 rows, 0.50 V drive limit")
    for p in result["analog"]:
        print(f"  {p['arch']} at {p['GBd']} GBd: held-out RMS {p['held_out_pooled_rms_pct']:.3f}%, "
              f"{p['avoided_V_MAC_fraction']:.3%} of full V MACs avoided after digital correction")
    p = result["protected"]
    print(f"  Protected P256: {p['protected_GBd']} GBd / {p['slots']} slots = "
          f"{p['cell_Gword_s']:.3f} Gword/s per cell")
    print("MNIST component test | 4,096 paired 16-term dot products")
    for p in result["power"]:
        print(f"  P256 at 80 GBd, {p['power_mW']} mW/source: dot error SD {p['sigma_pct_span']:.3f}% of span")
