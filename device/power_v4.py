"""Bank power and energy per MAC after adding charge accumulation and grouped detection.

Uses power_v3.py unchanged (read-only import) and adds:
  - per-bank digital accumulators: every ADC reading is scaled by the tile's s_x * s_w and added to an FP32 sum,
    about 2 operations per reading. Energy per reading (low, central, high) = (0.1, 0.5, 2.0) pJ: an FP16 multiply
    plus an FP32 add in a 4-5 nm logic process is a few tenths of a pJ; the high end allows register and wire
    overheads. Assumption, no measured accumulator of this kind.
  - several detector pairs (and TIAs) per output row, as noise4.py needs for optical summation over 16, 8 or 4
    wavelengths; their outputs are summed in analog before one ADC per row, as in power_v3's 3-pair variant;
  - the measured loss budget of noise4.py: the photodiode bias current follows R * eta * P_wg;
  - the DAC energy at the central level follows power_v3's own model at the new clock: 8 ENOB scaled from the imec
    DAC's ENOB averaged over the signal band 0..f/2 (4.65 bit at 170 GBd, as in power_v3; higher at lower clocks).
    Low and high levels keep power_v3's values;
  - at clocks of tens of GBd, parts that the 170 GBd design needed only for speed can be slower and cheaper:
    lumped weight cells (C V^2 per rewrite, power_v3's 'lumped' value; the rewrite window is 2048 / f, e.g. 73 ns at
    28 GBd, so a ~1 ns switch is enough) and input modulators driven directly by the DAC (CMOS-voltage TFLN
    modulators were shown at 45 GHz bandwidth). Both are marked 'slow parts' below.
Energy per MAC = bank busy power / (48 * 48 * f). The H200 reference is 700 W at 989 TMAC/s dense FP8 peak
(1,979 TFLOPS) = 0.71 pJ/MAC.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, HERE)
import power_v3 as pv3  # noqa: E402
import noise4 as n4  # noqa: E402

E_ACC = (0.1e-12, 0.5e-12, 2.0e-12)
H200_PJ_PER_MAC = 700 / 989e12 * 1e12


def bank(level, f, n_rx=1, R=0.81, eta=0.5, p_wg=0.125, slow=False, e_acc=None, design=False):
    """design=True: power_v3's own bank (its photodiode that carries 25 mA, and the optical power raised to keep the
    noise model's photocurrent), plus the accumulators."""
    if design:
        parts, static = pv3.bank_parts(level, None, f)
        parts = dict(parts)
        parts["accumulators"] = pv3.TILE * f * (E_ACC[pv3.LEVELS.index(level)] if e_acc is None else e_acc) * pv3.K_REG
        return parts, static
    over = {"pd": (R, 2.0), "p_wg": p_wg, "p_tia": n_rx * pv3.val("p_tia", level)}
    if level == "central":
        over["e_dac"] = pv3.e_dac_at(8, pv3.dac_band_enob(f / 2))
    if slow:
        over.update({"cell": ("lumped", None), "p_drv": 0.0})
    parts, static = pv3.bank_parts(level, over, f)
    parts = dict(parts)
    parts["pd_bias"] = pv3.TILE * R * eta * p_wg * 2.0 * pv3.K_REG    # power_v3 uses its own eta = 0.5 here
    parts["accumulators"] = pv3.TILE * f * (E_ACC[pv3.LEVELS.index(level)] if e_acc is None else e_acc) * pv3.K_REG
    return parts, static


def pj_per_mac(parts, f):
    return sum(parts.values()) / (pv3.CELLS * f) * 1e12


if __name__ == "__main__":
    L12 = n4.path_db(groups=12, crossings=47, mux=n4.MUX_DB[12] + n4.EDGE_DB[12])   # worst path, edge channel
    L6 = n4.path_db(groups=6, crossings=47, mux=n4.MUX_DB[6] + n4.EDGE_DB[6])
    L12loc = n4.path_db(groups=12, crossings=3, mux=n4.MUX_DB[12] + n4.EDGE_DB[12])
    L3 = n4.path_db(groups=3, crossings=47)
    Le = n4.path_db(groups=1, crossings=0)
    variants = [
        ("12-05 design, 1 pair per row (power_v3's bank + accumulators)", dict(design=True), 170e9, False),
        ("12-05 loss assumption, 3 pairs per row", dict(n_rx=3, R=0.81, eta=0.5), None, False),
        ("measured TFLN losses, 12 pairs x 4-ch AWG (edge ch.), fast parts", dict(n_rx=12, R=n4.R_TFLN, eta=n4.db(L12)), None, False),
        ("measured TFLN losses, 12 pairs x 4-ch AWG (edge ch.), slow parts", dict(n_rx=12, R=n4.R_TFLN, eta=n4.db(L12)), None, True),
        ("measured TFLN losses, 12 pairs, detectors inside the array (3 crossings), slow parts",
         dict(n_rx=12, R=n4.R_TFLN, eta=n4.db(L12loc)), None, True),
        ("measured TFLN losses, 6 pairs x 8-ch AWG (edge ch.), slow parts", dict(n_rx=6, R=n4.R_TFLN, eta=n4.db(L6)), None, True),
        ("measured TFLN losses, 3 pairs x 16-ch AWG, slow parts", dict(n_rx=3, R=n4.R_TFLN, eta=n4.db(L3)), None, True),
        # electrical sum: 3 summing nodes of 16 detector pairs per row, one amplifier each. Its clock is set to the
        # 20 GBd of the mainline-1 analog-sum precedent; the bandwidth of a 16-pair node is not measured (to be checked).
        ("electrical sum at 20 GBd (precedent's rate; 16-pair node bandwidth to be checked), slow parts",
         dict(n_rx=3, R=n4.R_TFLN, eta=n4.db(Le)), 20e9, True),
    ]
    print(f"Path losses (dB): 12 pairs {L12:.2f}, 6 pairs {L6:.2f}, 3 pairs {L3:.2f}, electrical sum {Le:.2f}")
    print(f"H200 reference: {H200_PJ_PER_MAC:.2f} pJ/MAC at dense FP8 peak\n")
    print(f"{'variant':86s} {'clock':>9s} {'bank W':>8s} {'pJ/MAC':>7s} {'x H200':>7s}  largest parts (W)")
    for name, kw, f, slow in variants:
        nk = {k: v for k, v in kw.items()}
        if f is None:
            f = n4.equal_clock(R=nk["R"], eta=nk["eta"], n_rx=nk["n_rx"],
                               i_n=n4.I50 if "electrical" in name else n4.n3.BEST["i_n"])
        for level in ("central", "low", "high"):
            parts, _ = bank(level, f, slow=slow, **nk)
            tot = sum(parts.values())
            pj = pj_per_mac(parts, f)
            top = ", ".join(f"{k} {v:.0f}" for k, v in sorted(parts.items(), key=lambda kv: -kv[1])[:4])
            label = name if level == "central" else f"   ({level})"
            print(f"{label:86s} {f / 1e9:5.1f} GBd {tot:8.0f} {pj:7.3f} {pj / H200_PJ_PER_MAC:7.2f}  {top}")
    print("\nAccumulators at 170 GBd: 48 x 170e9 readings/s per bank = "
          f"{48 * 170e9:.2e}/s; central {48 * 170e9 * E_ACC[1] * 1.1:.1f} W per bank, "
          f"{90 * 48 * 170e9 * E_ACC[1] * 1.1 / 1e3:.2f} kW for 90 banks (low {90 * 48 * 170e9 * E_ACC[0] * 1.1 / 1e3:.2f}, "
          f"high {90 * 48 * 170e9 * E_ACC[2] * 1.1 / 1e3:.2f} kW)")
