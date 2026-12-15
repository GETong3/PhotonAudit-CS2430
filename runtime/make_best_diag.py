#!/usr/bin/env python3
"""Per input group, keep the power-of-two diagonal D only where it lowers the tile-model error (audit 2026-11-15).
For each layer and group (qkv, o, gu, down) compare sum over the group's projections of kappa_rms^2 (tile-model error
power per unit sigma_n^2, from capture_q3_ops.py's summary.json) with D ("d") and without ("none"); write D or ones.
Usage: python make_best_diag.py CAPTURE_DIR OUT.npz"""
import json
import sys

import numpy as np

GROUP = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o", "gate_proj": "gu", "up_proj": "gu",
         "down_proj": "down"}
cap, out = sys.argv[1], sys.argv[2]
rows = json.load(open(f"{cap}/summary.json"))["rows"]
pw = {}
for r in rows:
    key = (r["layer"], GROUP[r["proj"]], r["cond"])
    pw[key] = pw.get(key, 0.0) + r["kappa_rms"] ** 2
with np.load(f"{cap}/stats.npz") as z:
    D = {k: z[k] for k in z.files if k.startswith("D_L")}
best, use = {}, {}
for (layer, g, cond) in pw:
    if cond != "d":
        continue
    k = f"D_L{layer:02d}_{g}"
    keep = pw[(layer, g, "d")] < pw[(layer, g, "none")]
    best[k] = D[k] if keep else np.ones_like(D[k])
    use.setdefault(g, []).append(keep)
np.savez(out, **best)
for g, v in sorted(use.items()):
    print(f"{g:5s}: D kept in {sum(v)}/{len(v)} layers")
tot = {c: sum(np.sqrt(v) for (l, g, cc), v in pw.items() if cc == c) for c in ("d", "none")}
tot_best = sum(np.sqrt(min(pw[(l, g, 'd')], pw[(l, g, 'none')])) for (l, g, c) in pw if c == "d")
print(f"sum over groups of sqrt(error power): D everywhere {tot['d']:.1f}, none {tot['none']:.1f}, best per group {tot_best:.1f}")
print("wrote", out)
