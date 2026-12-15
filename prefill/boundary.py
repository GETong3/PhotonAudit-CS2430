"""Price the MLP split against an H200 calibration. No throughput extrapolation."""
import math

from audit.common import close, index, require, rows
from audit.prefill import DIMS
from runtime.prefill import tp_service

HIDDEN, INTERMEDIATE, _, _ = DIMS["32B"]


def sweep(records, m=2048, baud=15.3, link=450.0):
    """Use one job and one M. Native measures a whole block, including activation."""
    require(isinstance(m, int) and m > 0 and all(math.isfinite(x) and x > 0 for x in (baud, link)),
            "Positive M, symbol rate and link bandwidth required")
    chosen = [r for r in records if int(r["M"]) == m]
    require(len({x["job"] for x in chosen}) == 1, "Expected one H200 job at this row count")
    grid = index(chosen, "gpu_share")
    require(len(grid) == 22 and ("native",) in grid, "Need 21 shares and the independent native timing")
    native = grid["native",]
    native_us = float(native["gpu_us"])
    require(int(native["gpu_rows"]) == INTERMEDIATE and math.isfinite(native_us) and native_us > 0,
            "Invalid native timing")
    p = tp_service.params("o15s", baud=baud * 1e9, link_bw=link * 1e9)
    values = []
    for (share,), row in grid.items():
        if share == "native":
            continue
        fraction = float(share)
        kept = int(row["gpu_rows"])
        gpu_us = float(row["gpu_us"])
        require(math.isfinite(gpu_us) and gpu_us >= 0 and (gpu_us == 0) == (kept == 0),
                "Invalid retained timing")
        require(kept == tp_service.keep_rows(INTERMEDIATE, fraction), "Wrong number of GPU channels")
        total, core, wbytes = tp_service.mlp_block_parts(p, m, HIDDEN, INTERMEDIATE - kept)
        wait_us = max(gpu_us, total * 1e6)
        values.append(dict(job=row["job"], M=m, gpu_pct=100 * fraction, gpu_us=gpu_us,
                           external_us=total * 1e6, core_us=core * 1e6, feed_us=wbytes / p["store_bw"] * 1e6,
                           slower_us=wait_us, native_us=native_us, block_ratio=native_us / wait_us))
    values.sort(key=lambda x: x["gpu_pct"])
    for i, row in enumerate(values):
        close(row["gpu_pct"], 5 * i)
    return values


def rate_for_target(cell, target, link=450.0):
    """Minimum clock for a fixed GPU share under ideal overlap, with both link directions.

    The calibration includes a GPU add. The live hook waits before that add, so this
    inverse is a design target for a block, not a prediction of server throughput.
    """
    require(all(math.isfinite(x) and x > 0 for x in (target, link)), "Invalid speed target or link")
    p = tp_service.params("o15s", link_bw=link * 1e9)
    m, pct = cell["M"], cell["gpu_pct"]
    ext = INTERMEDIATE - tp_service.keep_rows(INTERMEDIATE, pct / 100)
    require(ext > 0, "Clock is undefined without an external branch")
    target_us = cell["native_us"] / target
    fixed_s = p["sync"] + (p["in_bytes"] + p["out_bytes"]) * m * HIDDEN / p["link_bw"]
    tile = p["tile"]
    count = math.ceil(HIDDEN / tile) * math.ceil(ext / tile)
    waves = math.ceil(2 * count / p["banks"]) + math.ceil(count / p["banks"])
    feed_s = 3 * HIDDEN * ext * p["w_bytes"] / p["store_bw"]
    available_s = target_us * 1e-6 - fixed_s
    window_s = available_s / waves - p["t_sw"]
    if cell["gpu_us"] > target_us or available_s < feed_s or window_s <= 0:
        return None
    rate = m / window_s / 1e9
    # Evaluate the inverse independently with the same forward model used by the timer.
    check = tp_service.mlp_block_s(dict(p, baud=rate * 1e9), m, HIDDEN, ext) * 1e6
    close(check, target_us)
    return rate


def study():
    data = rows("prefill/mlp_calibration")
    sizes = sorted({int(row["M"]) for row in data})
    require(sizes == [128, 256, 512, 1024, 2048], "Expected five prompt lengths")
    curves = [sweep(data, m) for m in sizes]
    optima = [min(curve, key=lambda x: x["slower_us"]) for curve in curves]
    crossover = [dict(target=t, minimum_GBd=rate_for_target(optima[-1], t)) for t in (1, 2, 4)]
    picked = optima[-1]
    # Even with free transfers, eight small banks cannot do this share in the GPU time.
    channels = INTERMEDIATE - tp_service.keep_rows(INTERMEDIATE, picked["gpu_pct"] / 100)
    macs = 3 * HIDDEN * channels * picked["M"]
    small = macs / (8 * 16**2 * 20e9) * 1e6
    return dict(shares=[p for curve in curves for p in curve], optima=optima, thresholds=crossover,
                external_macs=macs, eight_bank_core_us=small)


def report(data):
    print("32B MLP only | recorded H200 branch + projected endpoint | 450 GB/s each way")
    print("  Rows    GPU share     GPU (us)   Engine (us)   Full GPU (us)")
    for p in data["optima"]:
        print(f"  {p['M']:4d}       {p['gpu_pct']:3.0f}%    {p['gpu_us']:9.2f}   "
              f"{p['external_us']:10.2f}   {p['native_us']:13.2f}")
    print(f"  Same assigned MACs on eight 16x16 banks at 20 GBd, arithmetic alone: "
          f"{data['eight_bank_core_us'] / 1000:.3f} ms")
    for p in data["thresholds"]:
        rate = p["minimum_GBd"]
        text = f"{math.ceil(1000 * rate) / 1000:.3f} GBd (rounded up)" if rate is not None else "unreachable"
        print(f"  2,048 rows at the selected share, {p['target']}x MLP target: {text}")
