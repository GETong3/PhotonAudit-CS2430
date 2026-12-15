"""Optical tile error and equal-error clock with a measured loss budget (PhotonAudit, grouped detection). Builds on noise3.py; read-only import of its constants.

Units. Every variance here is per output of one 48-input tile, in units of one product's full scale (the
noise plugin's units: PA_NOISE_TILE=48, PA_NOISE_SIGMA_N). The plugin applies the real tile absmax itself, so the
absmax growth G(k) of noise3.py is not needed. The quality runs at the 12-05 design point (170 GBd) used
sigma_n = noise3.plugin_sigma(48, 170e9) = 0.03605. Of its variance, the analog part (shot + TIA + RIN) is 1.2645e-3
(sigma 0.03556); the rest is the ADC term in noise3's convention (3x the per-conversion value, see the noise3
docstring note of 12-08).

Terms for one tile output at symbol rate f, noise bandwidth B = f/2, I_p = R * eta * P_wg / k per cell:
  shot  2 q (k I_p) B / I_p^2                 all k cells' light reaches detectors, however they are grouped
  TIA   n_rx * i_n^2 B / I_p^2                n_rx receiver noise sources whose outputs are summed
  RIN   k RIN B <x^2 w^2>
  ADC   (2 r)^2 / 12 * 4^-ENOB                one conversion per tile output; r in single-product units
  ISI   sum_{j != 0} h_j^2 * E[y^2]           Gaussian low-pass chain, NRZ symbols, independent neighbours

Equal-error clock: the highest f at which shot + TIA + RIN + ISI is no larger than the analog variance of the
12-05 design point at 170 GBd (1.2645e-3), with the ADC handled explicitly and identically (same r, same ENOB) on
both sides. If a variant uses a worse ADC, the difference is taken from the analog budget.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise3 as n3  # noqa: E402

Q, K = n3.Q, 48
KT = 1.380649e-23 * 300
I50 = math.sqrt(4 * KT / 50)                          # 50-ohm thermal noise current, 18.2 pA/sqrt(Hz)


def db(x):
    return 10 ** (-x / 10)


# ---- best measured component values (sources and read levels in notes/device_2026-12-08.md) -------------------
COMP = dict(
    mod_lowloss=0.5,      # dB on-chip, TFLN MZM (Wang et al., Nature 2018; abstract level)
    mod_fast=1.8,         # dB on-chip, >110 GHz hybrid Si/LN MZM (Valdez et al., Sci. Rep. 2022)
    split_stage=0.091,    # dB per 1x2 MMI stage, x-cut TFLN, 1550 nm (Li et al., Photonics 2024)
    crossing=0.070,       # dB per crossing, x-cut TFLN, all routing directions (Chen et al., Opt. Lett. 2023; full text)
    prop_db_cm=0.027,     # dB/cm, 10 cm LNOI waveguide (snippet level; the resonator value 0.013 dB/cm is lower)
    awg16=8.4,            # dB, 16 ch x 500 GHz TFLN AWG (Yu et al., ACS Photonics 2022, as tabulated by Yi et al. 2024)
    awg8_400=3.9,         # dB, 8 ch x 400 GHz x-cut TFLN AWG, central channel (Yi et al., Light Sci. Appl. 2024; full text)
    awg8_200=4.8,         # dB, 8 ch x 200 GHz, central channels; 5.7 dB at the edge (same paper)
    awg4_400=2.4,         # dB, 4 ch x 400 GHz, central channel; about 1.2 dB worse at the edge (same paper)
)
R_TFLN = 0.55             # A/W, InP MUTC bonded on TFLN, waveguide-referenced, 97 GHz (Wei et al., Light Adv. Manuf. 2023)
R_TFLN_FAST = 0.40        # A/W, same paper, 110 GHz device
R_INP = 0.81              # A/W, InP waveguide MUTC with spot-size converter, 206 GHz (noise3.BEST; not on TFLN)


def path_db(groups=3, crossings=47, mod=COMP["mod_lowloss"], length_cm=1.5, mux=None):
    """Excess loss from the input waveguide to the photodiode, excluding the intrinsic 1/k split."""
    if mux is None:
        mux = {1: 0.0, 3: COMP["awg16"], 6: COMP["awg8_400"], 12: COMP["awg4_400"]}[groups]
    return 2 * mod + 6 * COMP["split_stage"] + crossings * COMP["crossing"] + length_cm * COMP["prop_db_cm"] + mux


def analog(f, R=0.81, eta=0.5, P_wg=0.125, i_n=n3.BEST["i_n"], n_rx=1, rin_db=n3.BEST["rin_db"], xw2=0.1, k=K):
    B = f / 2
    ip = R * eta * P_wg / k
    out = dict(shot=2 * Q * k * B / ip, tia=n_rx * i_n ** 2 * B / ip ** 2, rin=k * 10 ** (rin_db / 10) * B * xw2)
    out["analog"] = out["shot"] + out["tia"] + out["rin"]
    out["ip_uA"] = ip * 1e6
    out["row_mA"] = k * ip * 1e3
    return out


def adc(r, enob):
    return (2 * r) ** 2 / 12 * 4.0 ** -enob


def isi_taps(f, fc, span=6):
    """Sampled pulse response of an NRZ symbol through a Gaussian low-pass with 3-dB bandwidth fc (sample at the
    symbol centre). Returns h_0 and sum_{j != 0} h_j^2."""
    s = math.sqrt(math.log(2)) / (2 * math.pi * fc)       # impulse-response std of a Gaussian with 3-dB bw fc
    T = 1 / f
    phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    h = [phi((j * T + T / 2) / s) - phi((j * T - T / 2) / s) for j in range(-span, span + 1)]
    h0 = h[span]
    return h0, sum(x * x for x in h) - h0 * h0


def chain_bw(*bws):
    return sum(b ** -2 for b in bws) ** -0.5


# Edge channels of the AWGs, dB worse than the central channel: 4-ch 400 GHz device measured (about 1.2 dB); the
# 8-ch 400 GHz device's edge is not reported, so the measured difference of the 8-ch 200 GHz device (5.7 - 4.8 dB)
# is used. Same paper (Yi et al. 2024).
EDGE_DB = {12: 1.2, 6: 0.9}
MUX_DB = {3: COMP["awg16"], 6: COMP["awg8_400"], 12: COMP["awg4_400"]}
ENOB_PHOTONIC, ENOB_ELECTRONIC = 9.4, 7.43   # photonic ADC (theory, as in noise3); electronic ADC measured at 24 GS/s

DESIGN = dict(R=0.81, eta=0.5, P_wg=0.125, n_rx=1)
TARGET = analog(170e9, **DESIGN)["analog"]               # 1.2645e-3


def equal_clock(target=TARGET, fc=None, y2=0.0, extra=0.0, fmax=400e9, **kw):
    """Highest f with analog(f) + ISI(f) + extra <= target. fc: chain bandwidth for ISI (None = no ISI);
    y2: mean square tile output in product units; extra: extra variance (e.g. a worse ADC)."""
    def tot(f):
        v = analog(f, **kw)["analog"] + extra
        if fc:
            h0, s2 = isi_taps(f, fc)
            v += s2 / h0 ** 2 * y2
        return v
    if tot(1e8) > target:
        return None
    lo, hi = 1e8, fmax
    if tot(hi) <= target:
        return hi
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tot(mid) <= target else (lo, mid)
    return lo


if __name__ == "__main__":
    print(f"Design point (12-05): analog variance at 170 GBd {TARGET:.4e} (sigma {math.sqrt(TARGET):.5f}); "
          f"plugin sigma_n incl. the ADC term in noise3's convention: {n3.plugin_sigma(48, 170e9):.5f}")
    print(f"ADC variance per conversion, photonic 9.4 ENOB: r=4 {adc(4, 9.4):.2e}, r=8 {adc(8, 9.4):.2e}, "
          f"r=16 {adc(16, 9.4):.2e}; electronic 7.43 ENOB (24 GS/s): r=4 {adc(4, 7.43):.2e}, r=8 {adc(8, 7.43):.2e}")
    print()
    print("1) Path loss budgets from the best measured TFLN components (worst path, 47 crossings, 1.5 cm)")
    rows = []
    for g, name in ((3, "3 detector pairs per row, 16-channel AWG (8.4 dB)"),
                    (6, "6 detector pairs per row, 8-channel AWG at 400 GHz (3.9 dB)"),
                    (12, "12 detector pairs per row, 4-channel AWG at 400 GHz (2.4 dB)")):
        for cr in (47, 23):
            L = path_db(groups=g, crossings=cr)
            rows.append((f"{name}, {cr} crossings", L, dict(R=R_TFLN, eta=db(L), n_rx=g)))
    L_e = path_db(groups=1, crossings=0)
    rows.append(("electrical sum: detector pair at every cell, 16 pairs per node, no mux or crossings", L_e,
                 dict(R=R_TFLN, eta=db(L_e), n_rx=6, i_n=I50)))
    rows.append(("12-05 design (assumed 3 dB, InP photodiode 0.81 A/W, one pair per row)", 3.01, DESIGN))
    rows.append(("12-05 design with 3 detector pairs per row (3 TIAs)", 3.01, dict(DESIGN, n_rx=3)))
    print(f"  {'variant':92s} {'loss dB':>7s} {'R*eta A/W':>9s} {'clock GBd':>9s} {'I_row mA':>8s}  shot/tia share")
    for name, L, kw in rows:
        f = equal_clock(**kw)
        a = analog(f, **kw)
        print(f"  {name:92s} {L:7.2f} {kw['R'] * kw['eta']:9.3f} {f / 1e9:9.1f} {a['row_mA']:8.2f}  "
              f"{a['shot'] / a['analog']:.2f}/{a['tia'] / a['analog']:.2f}")
    print("  (electrical sum: the node bandwidth of 16 photodiode pairs plus wiring is not measured; see notes)")
    print()
    print("2) Loss sweep relative to the 12-05 design (R*eta = 0.405 A/W), 3 detector pairs per row")
    for extra_db in (0, 3, 6, 9, 12, 15):
        kw = dict(R=0.81, eta=0.5 * db(extra_db), n_rx=3)
        f = equal_clock(**kw)
        print(f"  +{extra_db:2d} dB (total {3 + extra_db:2d} dB with the InP photodiode): {f / 1e9:6.1f} GBd")
    print()
    print("3) Input power: 125 mW per input (as used; the source's wording is 'on chip', but its numbers suggest "
          "about 50 mW at the modulator)")
    for P in (0.125, 0.05):
        kw = dict(R=R_TFLN, eta=db(path_db(3, 47)), n_rx=3, P_wg=P)
        f = equal_clock(**kw)
        print(f"  P_wg {P * 1e3:4.0f} mW, best measured TFLN path (3 pairs, 47 crossings): {f / 1e9:6.1f} GBd")
    print()
    print("4) Inter-symbol interference: chain bandwidths and the ISI variance relative to the signal power")
    chains = {"12-05 design chain (fast modulator 175 GHz, InP PD 206 GHz, TIA 133 GHz, photonic ADC 120 GHz)":
              chain_bw(175e9, 206e9, 133e9, 120e9),
              "best TFLN path (low-loss modulator, PD 97 GHz, TIA 133 GHz, ADC 120 GHz), modulator 45 GHz":
              chain_bw(45e9, 97e9, 133e9, 120e9),
              "same, modulator 100 GHz": chain_bw(100e9, 97e9, 133e9, 120e9)}
    for name, fc in chains.items():
        print(f"  {name}: chain 3-dB bandwidth {fc / 1e9:.0f} GHz")
        for f in (10e9, 20e9, 40e9, 80e9, 170e9):
            h0, s2 = isi_taps(f, fc)
            print(f"    {f / 1e9:4.0f} GBd: main tap {h0:.3f}, ISI/signal {s2 / h0 ** 2:.2e}")

    print()
    print("5) Main configuration: worst path = 47 crossings and the AWG's edge channel. Every cell of a row is "
          "calibrated down to the row's weakest path, so the weakest path sets the error of the whole row.")
    main = {}
    for g in (12, 6):
        L = path_db(groups=g, crossings=47, mux=MUX_DB[g] + EDGE_DB[g])
        kw = dict(R=R_TFLN, eta=db(L), n_rx=g)
        f = equal_clock(**kw)
        main[g] = (L, kw, f)
        print(f"  {g:2d} detector pairs per row, worst path with the edge channel: loss {L:.2f} dB, clock {f / 1e9:5.1f} GBd "
              f"(Tier B': measured losses, photonic ADC as in the design point)")
    print("  Tier A (every part measured): electronic ADC, 7.43 ENOB at 24 GS/s, instead of the photonic ADC's 9.4 ENOB "
          "(theory). The extra ADC variance is taken from the analog budget. r = ADC range in single-product units; "
          "the 12-05 design point corresponds to r = 4 in noise3's convention, the 48-input range is being measured.")
    for r in (4, 6, 8):
        extra = adc(r, ENOB_ELECTRONIC) - adc(r, ENOB_PHOTONIC)
        cells = []
        for g in (12, 6):
            f = equal_clock(extra=extra, **main[g][1])
            cells.append(f"{g} pairs {f / 1e9:5.1f} GBd" if f else f"{g} pairs: no clock reaches the target")
        print(f"    r = {r}: extra ADC variance {extra:.2e} ({extra / TARGET:.0%} of the analog budget); " + ", ".join(cells))
    h0, s2 = isi_taps(main[12][2], chain_bw(45e9, 97e9, 133e9, 120e9))
    print(f"  ISI at the 12-pair clock with the slow (45 GHz) modulator: ISI/signal {s2 / h0 ** 2:.1e} (negligible)")
    print("  Layout variant: each group's AWG and detector pair sit next to its 4 cells inside the array, so the worst cell "
          "crosses 3 waveguides instead of 47 (not the 12-05 layout; 576 detector pairs per bank inside the array, their "
          "TIA inputs wired out; not shown in any measured device)")
    L = path_db(groups=12, crossings=3, mux=MUX_DB[12] + EDGE_DB[12])
    kw = dict(R=R_TFLN, eta=db(L), n_rx=12)
    f = equal_clock(**kw)
    main["local"] = (L, kw, f)
    h0, s2 = isi_taps(f, chain_bw(45e9, 97e9, 133e9, 120e9))
    print(f"    loss {L:.2f} dB, clock {f / 1e9:5.1f} GBd; ISI/signal with the 45 GHz modulator {s2 / h0 ** 2:.1e}")
    for r in (4, 6, 8):
        extra = adc(r, ENOB_ELECTRONIC) - adc(r, ENOB_PHOTONIC)
        f2 = equal_clock(extra=extra, **kw)
        print(f"    Tier A, r = {r}: {f2 / 1e9:5.1f} GBd")
    print("  Input power 50 mW instead of 125 mW (see 3):")
    for key in (12, "local"):
        kw = dict(main[key][1], P_wg=0.05)
        print(f"    {key}: {equal_clock(**kw) / 1e9:5.1f} GBd")
