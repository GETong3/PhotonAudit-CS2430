"""Reproduce the decode path or inspect the batch choices for one projection."""
from audit import baseline, decode, tiles
from . import routing

STUDIES = {"baseline": baseline, "tiles": tiles, "decode": decode, "routing": routing}


def inspect(group, batch_sizes):
    """Read the held-out batch comparison without using it to reselect a route."""
    result = routing.study()
    by_pair = {(p["group"], p["M"]): p for p in result["policy"]}
    prices = {p["M"]: p for p in result["budget"]}
    print(f"H200 | Qwen3-32B {group} | 20 GBd | odd-layer medians")
    print("  Rows    FP8 (us)   GPU + timer (us)   Selected    Captured")
    for m in batch_sizes:
        p = by_pair[group, m]
        selected = "yes" if p["selected"] else "no"
        captured = "yes" if p["captured"] else "no"
        print(f"  {m:4d}    {p['odd_native_us']:8.2f}   {p['odd_join_us']:16.2f}   "
              f"{selected:>8s}    {captured:>8s}")
    print("Selected uses even layers. Captured also requires a graph at this physical size.")
    if group == "gate_up_proj":
        print("  Rows    Read (us)    Compute (us)    Endpoint incl. transfers (us)")
        for m in batch_sizes:
            budget = prices[m]
            print(f"  {m:4d}    {budget['feed_us']:9.2f}    {budget['core_us']:12.2f}    "
                  f"{budget['side_us']:29.2f}")
