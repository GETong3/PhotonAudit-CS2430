"""Error of one optical tile output from best-of-field device values (literature projections, independent of the measured
receiver example). See the device notes in the repository.

Encoding (balanced detection): each cell's light splits onto a detector pair as I_p (1 +- x w)/2, x, w in [-1, 1]
normalized by the tile's input / weight absmax. The pair difference is I_p x w; the pair sum is I_p whatever the data.
A k x k tile fans each input waveguide out to k cells, so with P_wg optical power per input waveguide and a path
transmission eta, I_p = R * eta * P_wg / k per cell. The k cells of one output row sum their photocurrents on one node.
Noise of one output in a noise bandwidth B = f/2 (Nyquist, symbol rate f), in units of one product's full scale I_p:
  shot   2 q (k I_p) B / I_p^2
  TIA    i_n^2 B / I_p^2
  RIN    k * RIN * B * <x^2 w^2>       (balanced detection cancels the common part; the signal part remains)
  ADC    quantization over +-r, r in units of ONE PRODUCT's full scale (not of the output RMS; corrected 12-08):
         (2r)^2/12 * 4^-ENOB = 2565 (r / 2^ENOB)^2 in V0 units, per conversion. adc_range.py tested r <= 4 on
         unrotated 16-input tiles only; after the rtp Hadamard rotations a 48-product sum needs a larger r (see
         notes/audit_response_2026-12-08.md item 3.1). Below, this term is not multiplied by 16/k or G(k).
  DAC    3290 * 4^-ENOB in V0 units (adc_dac fit, 16-sum)
V0 = 0.0114^2 is the unit of the A100 KL runs (16-input tiles). A k-input tile has 16/k times fewer tiles per output
row, so its row error equals that of a 16-tile with variance (16/k) * sigma_k^2 * G(k).
G(k) = growth of the tile absmax with tile size (tile_absmax.py, Qwen3-8B and 32B captures, per-projection median):
the optics encodes inputs and weights relative to the tile absmax, and a larger tile has a larger absmax, so the
shot and TIA terms (fixed in units of the full scale) grow by G. The RIN term (proportional to the signal) does not.
The ADC term is kept at its 16-tile value (12-08 note: with r in product units it would also scale by (16/k) * G,
which is 0.68 at k = 48, chosen order; so this term is slightly conservative here, apart from the range r). Two
encodings:
  natural  input channels in model order
  chosen   input channels sorted by size so that each tile holds similar channels, per projection only where this
           helps on calibration tokens (a free column permutation of W; activation side folded into the previous layer)
"""
import math

Q = 1.602e-19
V0 = 0.0114**2

BEST = dict(
    R=0.81,            # A/W, MUTC photodiode, 206 GHz, Li et al. arXiv:2501.02812 (saturates at 9.3 mA)
    i_n=13.9e-12,      # A/sqrt(Hz), InP DHBT TIA, 133 GHz, Giannakopoulos et al. (UCL)
    P_wg=0.125,        # W per input waveguide, TFLN link input-referred (lit_tfln_power.md); 0.22 W in PPLN
    eta=0.5,           # path transmission modulator -> detector (ASSUMPTION, ~3 dB; the best measured TFLN components add
                       # up to ~12 dB with the photodiode, see notes/device_2026-12-08.md)
    rin_db=-166.0,     # dBc/Hz, 519 mW C-band DFB, Xie et al. Opt. Express 2026
    xw2=0.1,           # <x^2 w^2> of normalized operands (order of magnitude; RIN term is small anyway)
    r=4.0,             # ADC full scale +-r in single-product units (corrected 12-08; adc_range.py: unrotated 16-tiles)
    adc_enob=9.4,      # photonic sliced ADC, 120 GHz, jitter-limited theory, Zazzi et al. arXiv:2004.05836
    dac_enob=None,     # Ideal drive for the ceiling. Use a finite value to add DAC error.
)


# per-projection median of G over both models (larger of 8B / 32B); 48 and 96 interpolated geometrically
GROWTH = {
    None: {k: 1.0 for k in (16, 32, 48, 64, 96, 128)},
    "natural": {16: 1.0, 32: 2.08, 48: 2.96, 64: 4.21, 96: 5.87, 128: 8.19},
    "chosen": {16: 0.84, 32: 1.51, 48: 2.05, 64: 2.79, 96: 3.80, 128: 5.17},
}


def terms(k, f, growth="chosen", clip=0.0, **kw):
    p = dict(BEST, **kw)
    g = GROWTH[growth][k]
    B = f/2
    Ip = p["R"]*p["eta"]*p["P_wg"]/k
    shot = 2*Q*k*Ip*B/Ip**2
    tia = p["i_n"]**2*B/Ip**2
    rin = k*10**(p["rin_db"]/10)*B*p["xw2"]
    eq = 16/k                                    # k-tile -> 16-tile equivalent
    out = dict(shot=shot/V0*eq*g, tia=tia/V0*eq*g, rin=rin/V0*eq,
               adc=2565*(p["r"]/2**p["adc_enob"])**2 + clip if p["adc_enob"] else 0.0,
               dac=3290*4**-p["dac_enob"]*g if p["dac_enob"] else 0.0)
    out["total"] = sum(out.values())
    out["Ip_mA"] = Ip*1e3
    return out


def max_k(f, budget, ks=(16, 32, 48, 64, 96, 128), **kw):
    ok = [k for k in ks if terms(k, f, **kw)["total"] <= budget]
    return max(ok) if ok else None


def plugin_sigma(k, f, **kw):
    """Per-product noise std for the plugin's k-tile model (PA_NOISE_TILE=k, PA_NOISE_SIGMA_N), in units of one
    product's full scale. The plugin computes the real tile absmax, so G(k) is left out here; the ADC term is converted
    as if it scaled like the others (it does not grow with G: slightly conservative)."""
    t = terms(k, f, growth=None, **kw)
    return math.sqrt((t["total"]) * V0 * k / 16)


def max_f(k, budget, fmax=240e9, step=5e9, **kw):
    """Highest clock (multiple of step, <= fmax) whose error fits the budget; None if even step fails."""
    f = fmax
    while f >= step and terms(k, f, **kw)["total"] > budget:
        f -= step
    return f if f >= step else None


if __name__ == "__main__":
    print("Tile output error in V0 units (16-tile equivalent), best-of-field values, channel order 'chosen'")
    for f in (60e9, 100e9, 160e9, 240e9):
        for k in (16, 32, 48, 64):
            t = terms(k, f)
            print(f"  {f/1e9:3.0f} GBd k={k:3d}: total {t['total']:5.2f}  shot {t['shot']:5.2f} tia {t['tia']:5.3f} "
                  f"rin {t['rin']:5.3f} adc {t['adc']:5.3f} dac {t['dac']:5.3f}  (I_p {t['Ip_mA']:.2f} mA per cell)")
    print("\nHighest clock within the SWE prefill budget (4.5 V0), clock ceiling 240 GBd, and the optical MAC rate of 90 banks:")
    variants = [("best, channel order chosen", {}),
                ("best, natural channel order", dict(growth="natural")),
                ("best, no absmax growth (old assumption)", dict(growth=None)),
                ("P_wg 220 mW (PPLN), chosen", dict(P_wg=0.22)),
                ("electronic ADC 6.67 b, range 2.83, <= 72 GBd, chosen", dict(adc_enob=6.67, r=2.83, clip=0.08, fmax=72e9)),
                ("DAC 6.62 b (imec, low frequency), chosen", dict(dac_enob=6.62)),
                ("DAC 4.11 b (imec at 72.8 GHz), chosen", dict(dac_enob=4.11))]
    for name, kw in variants:
        row = []
        for k in (16, 32, 48, 64, 128):
            f = max_f(k, 4.5, **kw)
            row.append(f"k={k:3d} " + (f"{f/1e9:3.0f} GBd {90*k*k*f/1e15:4.1f}" if f else "  none      "))
        print(f"  {name:52s} " + "  ".join(row))
    print("  (PMAC/s after the clock)")
