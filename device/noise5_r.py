"""Equal-error clocks with the ADC ranges measured at 48 inputs (see data/quality/ranges.csv).

noise4.py assumed the ADC range of the 12-05 design point, r = 4 product units, for every readout, so the ADC term
cancelled between the design point and the variants (tier B') or was the difference of two ENOBs at the same r
(tier A). Branch B measured the range each class of readout needs (data/quality/ranges.csv: clipping
rate below 1e-4 within the class, larger of 8B and 32B): qkv 6, o 6, gu 24, down 16, qk 12, pv 8. With these ranges
the quantization variance (2r)^2/12 * 4^-ENOB grows with r^2, and it is no longer the same as the design point's.

Criterion (same convention as noise4): for a readout of class c,
    analog(f) + ISI(f) + [adc(r_c, ENOB) - adc(4, 9.4)] <= TARGET (1.2645e-3),
i.e. the design point keeps its r = 4 photonic ADC on the right-hand side. (The quality runs used sigma_n^2 =
TARGET + 3 * adc(4, 9.4), noise3's convention, so this is conservative by 2 * adc(4, 9.4) = 1.9% of TARGET.)
Two ways to combine the classes, since all readouts of a bank share one clock:
  strict : every class meets the criterion, so the class with the largest r (gu, 24) sets the clock;
  average: the readout-weighted mean of the ADC term meets it (weights = readout shares of section 2, 8B and 32B).
Tier B' uses the photonic ADC's 9.4 ENOB (theory, as the design point); tier A the electronic ADC's 7.43 ENOB
(measured at 24 GS/s). The ISI term only matters near 170 GBd (noise4: negligible below ~50 GBd); with the mean
square readout E[y^2] (y2 below; branch B measures it) it is added for the design point's own parts (chain 74 GHz).
Usage: python3 noise5_r.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise4 as n4  # noqa: E402

R_CLASS = dict(qkv=6, o=6, gu=24, down=16, qk=12, pv=8)
SHARE = {"8B": dict(qkv=.128, o=.085, gu=.511, down=.253, qk=.012, pv=.011),
         "32B": dict(qkv=.106, o=.084, gu=.528, down=.264, qk=.0095, pv=.0088)}
# Mean square readout E[y^2] per class (product units squared), branch B: 32B job 239703 row 1 (q32_tf_m2v3rtp170_msq,
# every 8th call logged) and 8B job 239531 row 1 (tf_m2v3rtp170_msq); quality_fix data tdiag_{8b,32b}_msq.
Y2 = {"8B": dict(qkv=1.39, o=1.35, gu=2.09, down=1.64, qk=5.84, pv=1.13),
      "32B": dict(qkv=1.39, o=1.40, gu=1.71, down=1.60, qk=5.31, pv=1.08)}
FC_DESIGN = n4.chain_bw(175e9, 206e9, 133e9, 120e9)   # the design point's own parts: modulator, PD, TIA, photonic ADC
FC_SLOW = n4.chain_bw(45e9, 97e9, 133e9, 120e9)       # low-clock parts: 45 GHz CMOS-driven modulator, measured PD
T = n4.TARGET
BASE_ADC = n4.adc(4, n4.ENOB_PHOTONIC)


def isi_clocks(kw, fc, model, enob=9.4):
    """Equal-error clocks with ISI (no equalizer): r = 4 for all classes (readout-weighted E[y^2]); strict (every
    class at its own r and E[y^2]; the slowest class sets the clock); average (readout-weighted ADC term and E[y^2])."""
    sh, y2 = SHARE[model], Y2[model]
    tot = sum(sh.values())
    y2avg = sum(sh[c] * y2[c] for c in R_CLASS) / tot
    out = {"r4": clock(kw, extra(4, enob), fc=fc, y2=y2avg)}
    per = {c: clock(kw, extra(r, enob), fc=fc, y2=y2[c]) for c, r in R_CLASS.items()}
    out["strict"] = None if any(v is None for v in per.values()) else min(per.values())
    out["strict_class"] = min(per, key=lambda c: per[c] if per[c] is not None else -1)
    ex_avg = sum(sh[c] * n4.adc(r, enob) for c, r in R_CLASS.items()) / tot - BASE_ADC
    out["average"] = clock(kw, ex_avg, fc=fc, y2=y2avg)
    out["y2avg"] = y2avg
    out["per"] = per
    return out


def extra(r, enob):
    return n4.adc(r, enob) - BASE_ADC


def clock(kw, ex, fc=None, y2=0.0):
    f = n4.equal_clock(extra=ex, fc=fc, y2=y2, **kw)
    return f


if __name__ == "__main__":
    L12 = n4.path_db(groups=12, crossings=47, mux=n4.MUX_DB[12] + n4.EDGE_DB[12])
    L12loc = n4.path_db(groups=12, crossings=3, mux=n4.MUX_DB[12] + n4.EDGE_DB[12])
    layouts = [("12-05 design point (tier B: 3 dB assumed, 0.81 A/W, 1 pair)", dict(n4.DESIGN)),
               ("12 pairs, row-end detectors (main)", dict(R=n4.R_TFLN, eta=n4.db(L12), n_rx=12)),
               ("12 pairs, detectors inside the array", dict(R=n4.R_TFLN, eta=n4.db(L12loc), n_rx=12))]
    print(f"TARGET (analog variance of the design point at 170 GBd) {T:.4e}; design ADC r=4, 9.4 ENOB {BASE_ADC:.3e}")
    print("\nQuantization variance per readout, % of TARGET, and the extra over the design point's r = 4 / 9.4 ENOB:")
    for c, r in R_CLASS.items():
        print(f"  {c:5s} r = {r:2d}: 9.4 ENOB {n4.adc(r, 9.4) / T:6.1%} (extra {extra(r, 9.4) / T:+6.1%}); "
              f"7.43 ENOB {n4.adc(r, 7.43) / T:7.1%} (extra {extra(r, 7.43) / T:+7.1%})")
    for m, sh in SHARE.items():
        for enob in (9.4, 7.43):
            avg = sum(sh[c] * n4.adc(r, enob) for c, r in R_CLASS.items()) / sum(sh.values())
            print(f"  readout-weighted mean, {m}, {enob} ENOB: {avg / T:.1%} of TARGET (extra {(avg - BASE_ADC) / T:+.1%})")
    print("\nEqual-error clocks (GBd). 'none' = the ADC term alone exceeds the budget, no clock reaches it.")
    hdr = ["r = 4 (noise4)", "strict (gu, r = 24)", "average 8B", "average 32B"]
    for name, kw in layouts:
        for enob, tier in ((9.4, "B/B' (9.4 ENOB)"), (7.43, "A (7.43 ENOB)")):
            if tier.startswith("A") and "design" in name:
                continue
            cells = []
            for h in hdr:
                if h.startswith("r = 4"):
                    ex = extra(4, enob)
                elif h.startswith("strict"):
                    ex = extra(24, enob)
                else:
                    sh = SHARE[h.split()[1]]
                    ex = sum(sh[c] * n4.adc(r, enob) for c, r in R_CLASS.items()) / sum(sh.values()) - BASE_ADC
                f = clock(kw, ex)
                cells.append(f"{h}: " + (f"{f / 1e9:6.1f}" if f else "  none"))
            print(f"  {name:60s} tier {tier:16s} " + " | ".join(cells))
    # classes whose own r is small enough for tier A
    print("\nTier A per class (each class alone at its own r):")
    for name, kw in layouts[1:]:
        cells = []
        for c, r in R_CLASS.items():
            f = clock(kw, extra(r, 7.43))
            cells.append(f"{c} {f / 1e9:.1f}" if f else f"{c} none")
        print(f"  {name:45s} " + ", ".join(cells))
    # bank power and energy per MAC at these clocks (power_v4: low-clock parts for B'; power_v3's own bank for B)
    import power_v4 as pv4
    print("\nBank power and energy per MAC at the per-class-r clocks (central level; low-high in brackets):")
    for name, L, kwl, fs in (("12-05 design point", None, None, (170e9, 135.3e9, 115.0e9)),
                             ("12 pairs, row-end, slow parts", L12, 12, (19.2e9, 15.3e9, 13.0e9)),
                             ("12 pairs, in-array, slow parts", L12loc, 12, (49.7e9, 39.6e9, 33.6e9))):
        for f in fs:
            vals = {}
            for level in ("central", "low", "high"):
                if L is None:
                    parts, _ = pv4.bank(level, f, design=True)
                else:
                    parts, _ = pv4.bank(level, f, n_rx=kwl, R=n4.R_TFLN, eta=n4.db(L), slow=True)
                vals[level] = (sum(parts.values()), pv4.pj_per_mac(parts, f))
            print(f"  {name:32s} {f / 1e9:6.1f} GBd: {vals['central'][0]:6.0f} W, {vals['central'][1]:.2f} pJ/MAC "
                  f"({vals['low'][1]:.2f}-{vals['high'][1]:.2f}), {vals['central'][1] / pv4.H200_PJ_PER_MAC:.1f} x H200")
    h0, s2 = n4.isi_taps(170e9, FC_DESIGN)
    print(f"\nISI of the design point's own parts at 170 GBd (chain {FC_DESIGN / 1e9:.0f} GHz): {s2 / h0 ** 2:.2e} x E[y^2]")
    for model in Y2:
        sh, y2 = SHARE[model], Y2[model]
        y2avg = sum(sh[c] * y2[c] for c in R_CLASS) / sum(sh.values())
        print(f"  {model}: E[y^2] readout-weighted {y2avg:.2f} -> ISI {s2 / h0 ** 2 * y2avg / T:.1f} x TARGET; "
              f"qk ({y2['qk']}) {s2 / h0 ** 2 * y2['qk'] / T:.1f} x TARGET")
    for f in (49.7e9, 39.6e9, 33.6e9, 19.2e9):
        h0, s2 = n4.isi_taps(f, FC_SLOW)
        print(f"  low-clock chain ({FC_SLOW / 1e9:.0f} GHz) at {f / 1e9:.1f} GBd: ISI/signal {s2 / h0 ** 2:.1e}")
    print("\nEqual-error clocks with ISI included and no equalizer (GBd):")
    for name, kw, fc in ((layouts[0][0], layouts[0][1], FC_DESIGN), (layouts[1][0], layouts[1][1], FC_SLOW),
                         (layouts[2][0], layouts[2][1], FC_SLOW)):
        for model in Y2:
            o = isi_clocks(kw, fc, model)
            g = lambda v: f"{v / 1e9:6.1f}" if v else "  none"
            print(f"  {name:60s} {model}: r = 4 {g(o['r4'])} | strict {g(o['strict'])} (set by {o['strict_class']}) | "
                  f"average {g(o['average'])}")
