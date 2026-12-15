"""Reproduce the prefill path or vary the clock of one split feed-forward block."""
from math import ceil
from audit import controls, device, energy, layer, prefill, quality, systems, trace
from audit.common import rows
from . import boundary

STUDIES = {"boundary": boundary, "device": device, "layer": layer, "prefill": prefill,
           "trace": trace, "quality": quality, "systems": systems, "controls": controls,
           "energy": energy}


def inspect(m, share, rates, link):
    """Keep the GPU share fixed, including when it ceases to be the fastest split."""
    records = rows("prefill/mlp_calibration")
    print(f"32B MLP | {m} prompt rows | {share}% GPU channels | {link:g} GB/s per direction")
    print("  GBd     H200 full (us)    GPU part (us)    Endpoint (us)    Ideal block ratio")
    for baud in rates:
        curve = boundary.sweep(records, m=m, baud=baud, link=link)
        cell = curve[share // 5]
        print(f"  {baud:6g}  {cell['native_us']:14.2f}    {cell['gpu_us']:13.2f}    "
              f"{cell['external_us']:13.2f}    {cell['block_ratio']:16.4f}x")
    print("H200 times are recorded. The slower branch sets the ideal overlap time.")
    if share:
        print("The server must also join both branches before the final add.")
    else:
        print("With all channels external, the server waits before copying the result.")
    for goal in (1, 2, 4):
        speed = boundary.rate_for_target(cell, goal, link=link)
        limit = "unreachable at this split" if speed is None else f"{ceil(speed * 1000) / 1000:.3f} GBd"
        print(f"  {goal}x block target: {limit}")
