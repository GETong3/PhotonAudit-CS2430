"""Power of the v3 reference engine (48 x 48 tiles, 170 GBd) as a function of its bank count B (12-06).

One bank = one 48 x 48 tile: 48 input modulators fed by DACs and drivers, 2,304 weight cells rewritten every
T / baud + t_sw = 2048 / 170 GBd + 70 ps = 12.1 ns while busy, 48 output rows, each with a balanced photodiode pair,
a TIA with an output stage and an ADC, and the data links between the converters and the digital logic.
Shared parts: logic dies (softmax, elementwise ops, the three precision fixes) and an HBM store.
The engine with B banks uses ceil(B / 7.5) logic dies (8 at B = 90, the PAENG170 spec). It keeps the full 19.2 TB/s
store (8 stacks) at every B: the weights are read once per batch whatever its size, so a smaller store makes small
batches store-limited (engine_check.py table 2: up to 7x slower at 128 tokens). With the full store every B is within
2% of the sweep's k = 90 / B run, or faster.

Device and link budget:
  - converters at the resolution the quality runs assumed (noise3.py: ADC 9.4 ENOB, DAC error negligible);
  - photodiodes that carry the 25 mA each diode needs (the noise model's 0.81 A/W device saturates at 9.3 mA);
    the optical power per input is raised by 0.81 / R so that the photocurrent, and so the noise, stay as designed;
  - weight-cell hold power from the measured spread of the tile-normalized weights (weight_v2.py), with a driver
    efficiency of 10% (measured broadband drivers 8-9%);
  - new items: TIA output stage, converter-to-logic data links, laser coupling loss, regulator loss on the laser.
Further sensitivity assumptions:
  - weight cells: the measured 8-9% driver efficiencies are for class-A data drivers, whose supply power does not fall
    with the signal level. A class-A driver sized for the cell's full +-1.1 V swing draws (1.1 V)^2 / (2 x 50 ohm) /
    9% = 134 mW per cell whatever weight it holds (central; 5% high). The earlier central (mean-square level / 10%)
    needs a held-level driver whose supply power follows the signal, which nobody has measured; it is now a
    sensitivity variant (energy_serving.py), and the lumped cell stays the low case;
  - DAC: the band-averaged ENOB of the imec 150 GS/s DAC is computed here (dac_band_enob: noise power = floor +
    a f^2 through the two measured points, averaged over 0-85 GHz = 4.65 bit), not quoted;
  - a trade-off table: a 6-7 ENOB DAC, or the optics at measured limits (TFLN input <= 125 mW, 0.5 A/W photodiode),
    at the clock where noise3.py gives the same output error as the quality runs' design point (170 GBd, no DAC
    error). The noise model's own DAC coefficient (adc_dac fit, 16-input tiles) gives these clocks; this budget was fixed before the later DAC quality sensitivity.

Each component has a (low, central, high) value with its source; "high" is the pessimistic end. Follow the units and assumptions beside the constants.

Two ways to treat an idle engine (between prefill batches):
  gated   : converters, drivers, weight electronics and links drop to IDLE_FRAC of their busy power (assumption, no
            source; the simulator has no wake-up time); lasers, heaters, photodiode bias and TIAs stay on; logic dies
            sit at their idle power; HBM draws its refresh power.
  always  : the banks and logic draw their busy power all the time.
Usage: python3 power_v3.py            (prints the per-bank breakdown and the engine power for several B)
"""
import math

BAUD = 170e9
TILE = 48
T_CHUNK = 2048
T_SW = 70e-12
F_W = 1 / (T_CHUNK / BAUD + T_SW)        # weight rewrites per second per cell while busy (82.5 MHz)
P_WG_NOISE = 0.125                       # W optical per input waveguide in the noise model (noise3.py BEST)
R_NOISE, ETA = 0.81, 0.5                 # A/W and path transmission of the noise model
I_ROW = R_NOISE * ETA * P_WG_NOISE       # A per output row through its detector pair (50.6 mA, 25 mA per diode)
CELLS = TILE * TILE
MAC_PER_S_BANK = CELLS * BAUD            # 3.92e14 MAC/s per bank
K_REG = 1.1                              # voltage-regulator loss on all electrical supplies, the laser's included
IDLE_FRAC = 0.1                          # gated parts: share of busy power when idle (assumption)
LINK_BITS = 8 + 10                       # bits per row per symbol across the converter-logic links (DAC in, ADC out)
V2_WEIGHT = 0.031                        # V^2, mean square cell drive, Qwen3-8B / 32B 48 x 48 tiles (weight_v2.py)
VPI_CELL = 2.2                           # V, weight cell Vpi (traveling-wave cell behind t_sw = 70 ps)
STORE_BW = 19.2e12                       # B/s, full store at every B
N_STACKS = 8
E_IMEC = 4.14e-12                        # J per sample, imec 150 GS/s 7-bit DAC, 5 nm (lit_dac_enob.md, V-paper)
IMEC_ENOB = ((0.15e9, 6.62), (72.8e9, 4.11))   # (output frequency, ENOB) measured points of that DAC


def dac_band_enob(f_nyq=BAUD / 2):
    """ENOB of the imec DAC for a signal spread evenly over 0..f_nyq: noise power N(f) = N_lo + a (f^2 - f_lo^2)
    through the two measured points (a jitter-like rise; my model, not the paper's), averaged over the band."""
    (f_lo, b_lo), (f_hi, b_hi) = IMEC_ENOB
    n_lo, n_hi = 4.0 ** -b_lo, 4.0 ** -b_hi
    n_avg = n_lo + (n_hi - n_lo) * (f_nyq ** 2 / 3 - f_lo ** 2) / (f_hi ** 2 - f_lo ** 2)
    return -math.log(n_avg, 4)


def e_dac_at(enob, base_enob=None):
    """J per sample at a target ENOB, scaling the imec energy by 2 per bit (my extrapolation)."""
    return E_IMEC * 2 ** (enob - (dac_band_enob() if base_enob is None else base_enob))


# name: ((low, central, high), source). Low = optimistic for the engine, high = pessimistic. [Rn] = reference list of
# lit_power_v3.md, [Vn] = reference list of lit_power_v4.md.
V = {
    "wpe": ((0.247, 0.19, 0.10), "laser wall-plug efficiency. 24.7%: best C-band DFB chip, 519 mW CW, 15 C, no TEC "
                                 "[R24]; 19%: comb + injection-locked amplifier system, measured (lit_components.md "
                                 "[26]); 10%: module, >= 10% at 400 mW (1310 nm) [R25], whether a TEC is included is "
                                 "not stated"),
    "couple_db": ((0.5, 1.2, 3.0), "dB laser-to-chip coupling loss into TFLN: 0.54-0.59 dB special fiber (Hu 2021, "
                                   "full text); 1.16 dB lensed fiber; 3 dB packaged IQ modulator (lit_power_v4.md "
                                   "item 2)"),
    "pd": (((0.6, 2.0), (0.5, 2.0), (0.25, 12.0)), "photodiode (A/W, reverse bias V) for 25 mA per diode at >= 85 "
                                                   "GHz. MUTCs carry 30 mA at > 100 GHz at about -2 V ([V14]-[V16]; "
                                                   "0.5 A/W is snippet-level, 0.6 A/W inferred); high: 0.25 A/W "
                                                   "commercial 100 GHz balanced module [V21] with the -12 V of the "
                                                   "25 mA linearity MUTC [R27]. Optical power per input = 0.125 W x "
                                                   "0.81 / R (same photocurrent as the noise model): 203 mW at "
                                                   "0.5 A/W, above the highest CW power measured in a TFLN "
                                                   "modulator, about 125 mW (lit_tfln_power.md Q1)"),
    "e_dac": ((e_dac_at(7, 6.62), e_dac_at(8), e_dac_at(8, 4.11)),
              "J per input sample. Only measured near-Nyquist DAC: imec 150 GS/s, 4.14 pJ, ENOB 6.62 at 0.15 GHz, "
              "4.11 at 72.8 GHz (lit_dac_enob.md); 4.65 averaged over a 0-85 GHz signal band (dac_band_enob, my "
              "model). Energy x2 per bit (my extrapolation). Central: 8 ENOB (DAC error 0.10 V0 against 6.71 V0 "
              "in total at 170 GBd, noise3.py) from the band average; low: 7 ENOB (+0.41 V0 = +6% error, same "
              "error as 159 GBd without DAC error) from the low-frequency ENOB; high: 8 ENOB from the Nyquist ENOB"),
    "p_drv": ((0.0, 0.725, 1.2), "W per input-modulator driver. A 100 GHz TFLN modulator needs Vpi 4.4 V (5 mm) "
                                 "[R11]; CMOS-direct drive shown only at 45 GHz (low = 0 assumes it at 100 GHz); "
                                 "725 mW: SiGe linear driver, 3.4-4 Vppd, > 70 GHz [R17]; 1.2 W: InP AMUX-driver at "
                                 "2 Vppd (snippet only) [R15]"),
    "p_heat_in": ((0.0, 1.25e-3, 40e-3), "W bias heater per input modulator, mean P_pi / 2. 2.5 mW P_pi with "
                                         "undercut trenches, 80 mW plain [R18]; low = no heater (EO bias)"),
    "p_tia": ((0.0255, 0.0345, 0.116), "W per row, TIA and its output stage. 25.5 mW: 130 nm InP DHBT TIA of the "
                                       "noise model, driving the ADC directly; 34.5 mW: TIA with a 50-ohm output "
                                       "buffer (IMS 2021, full text, lit_power_v4.md item 5); 116 mW: 28 nm CMOS "
                                       "48 GHz TIA"),
    "e_adc": ((9.9e-12, 26.0e-12, 52.0e-12), "J per output sample. No ADC with ENOB >= 7.5 at >= 50 GS/s exists. "
                                             "Best Walden FoM at >= 50 GS/s: 200 GS/s, 400 mW, 5.7 ENOB at 20 GHz "
                                             "input = 38.5 fJ/step (lit_best_converters.md). Central: 9.4 ENOB "
                                             "(noise3.py) at that FoM; low: 8.0 ENOB (+5.6% tile error, untested); "
                                             "high: 9.4 ENOB at 2x the FoM (ENOB about 1 bit lower at Nyquist input "
                                             "than at 20 GHz; a 72 GS/s chip loses 6 dB SFDR, Zhang ISSCC 2025)"),
    "e_link": ((0.02e-12, 0.05e-12, 0.29e-12), "J per bit, converters <-> logic, 48 x 170 GS/s x 18 bit = 147 Tb/s "
                                               "per bank. 0.02: hybrid bond, measured (Arm IEDM 2020, via a blog); "
                                               "0.05: hybrid bonding, vendor claim (Intel); 0.29: UCIe 2.5D, "
                                               "measured (JSSC 2026, abstract) (lit_power_v4.md item 1). Central "
                                               "assumes 3D bonding: 147 Tb/s per bank needs about 14 mm of die "
                                               "edge at UCIe's densest 2.5D rate (1,317 GB/s per mm), so 90 banks "
                                               "on 8 logic dies do not fit in 2.5D"),
    "cell": ((("lumped", None), ("class_a", 0.09), ("class_a", 0.05)),
             "weight cell drive. lumped: C V^2 per rewrite, 358 fJ (P256 SI calc), no hold power, 70 ps switching "
             "not shown. class_a: a terminated traveling-wave cell (the 33 ps switch behind t_sw = 70 ps) on a "
             "class-A driver sized for the full +-Vpi/2 = +-1.1 V swing; its supply power is the full-swing sine "
             "power (1.1 V)^2 / (2 x 50 ohm) = 12.1 mW over the efficiency, whatever level it holds: 9% central "
             "(measured broadband drivers 8-9%), 5% high (lit_power_v4.md item 4). held (variant only): a driver "
             "whose supply power follows the held level, mean V^2 = 0.031 V^2 (weight_v2.py) / 50 ohm over 30% "
             "(design estimate, no measured driver)"),
    "e_wdac": ((1e-12, 2e-12, 5e-12), "J per weight-DAC conversion at 82.5 MS/s, 8 bit (assumption, small)"),
    "p_heat_w": ((0.0, 1.25e-3, 40e-3), "W bias heater per weight cell. low: bias through the Pockels electrode "
                                        "(P256 cells, no drift in 2 h); central: undercut heater as for the inputs "
                                        "(the 33 ps switch used thermal bias against EO drift); high: plain heater"),
    "p_die": ((300.0, 400.0, 550.0), "W per logic die while the engine is busy. Not measured per die: B300 TDP "
                                     "1100 W [R8] (GB300 1400 W [R9]) for two dies plus 8 HBM3E stacks; "
                                     "(1100 - 8 x 41 W) / 2 = 386 W (my arithmetic, 41 W per stack from [R1]); "
                                     "high = 1100 / 2"),
    "p_die_idle": ((50.0, 90.0, 140.0), "W per logic die while idle: GPU idle is about 20% of TDP [R3], about "
                                        "120 W for an H100 SXM [R5]; 20% x 1100 W / 2, less HBM refresh "
                                        "(my arithmetic)"),
    "e_hbm_bit": ((3.44e-12, 6.5e-12, 6.9e-12), "J per bit read from HBM. 6.9: H200 HBM3E measured, 248 W at "
                                                "4.52 TB/s (my arithmetic) [R1]; 6.5: HBM4 model 6.24-6.73 [R1]; "
                                                "3.44: SK hynix HBM3E, second-hand [R2]"),
    "store_duty": ((0.4, 0.6, 0.9), "share of the HBM bandwidth used while the full engine (k = 1) is busy "
                                    "(store / matmul time 0.34-0.87 in engine_check.py)"),
    "p_hbm_idle_stack": ((2.0, 5.0, 7.0), "W idle + refresh per HBM stack: H200 total plotted on a 0-40 W axis for "
                                          "six stacks [R1] (no vendor value)"),
}
LEVELS = ("low", "central", "high")


def val(name, level, over=None):
    if over and name in over:
        return over[name]
    return V[name][0][LEVELS.index(level)]


def cell_power(level, over=None, f_w=F_W):
    """Weight-cell drive power per bank while busy (W), before regulator loss."""
    kind, eff = val("cell", level, over)
    if kind == "lumped":
        return CELLS * 358e-15 * f_w
    if kind == "class_a":
        return CELLS * (VPI_CELL / 2) ** 2 / (2 * 50) / eff
    if kind == "held":
        return CELLS * V2_WEIGHT / 50 / eff
    raise ValueError(kind)


def bank_parts(level, over=None, baud=BAUD):
    """Busy power of one bank by component (W); 'static' parts stay on when the engine is gated.
    over: component values replacing the level's (same keys as V), plus "p_wg" = optical power per input (W) to
    use instead of the noise model's photocurrent. baud: clock (the converters and weight rewrites follow it)."""
    r_pd, v_pd = val("pd", level, over)
    if over and "p_wg" in over:
        p_wg = over["p_wg"]
        i_row = r_pd * ETA * p_wg
    else:
        p_wg = P_WG_NOISE * R_NOISE / r_pd                    # same photocurrent as the noise model
        i_row = I_ROW
    f_w = 1 / (T_CHUNK / baud + T_SW)
    p = {
        "laser": TILE * p_wg * 10 ** (val("couple_db", level, over) / 10) / val("wpe", level, over) * K_REG,
        "dac": TILE * val("e_dac", level, over) * baud * K_REG,
        "driver": TILE * val("p_drv", level, over) * K_REG,
        "heater_in": TILE * val("p_heat_in", level, over) * K_REG,
        "pd_bias": TILE * i_row * v_pd * K_REG,              # two diodes in series, i_row / 2 each at v_pd
        "tia": TILE * val("p_tia", level, over) * K_REG,
        "adc": TILE * val("e_adc", level, over) * baud * K_REG,
        "links": TILE * baud * LINK_BITS * val("e_link", level, over) * K_REG,
        "weight_cells": cell_power(level, over, f_w) * K_REG,
        "weight_dacs": CELLS * val("e_wdac", level, over) * f_w * K_REG,
        "heater_w": CELLS * val("p_heat_w", level, over) * K_REG,
    }
    static = {"laser", "heater_in", "pd_bias", "tia", "heater_w"}
    return p, static


def n_logic(b):
    return 8 if b >= 90 else max(1, math.ceil(b / 7.5 - 1e-9))


def engine_power(b, level="central", logic_frac=False, bank_scale=1.0, over=None):
    """Power components (W) of an engine with b banks.

    banks_busy / banks_idle (gated), logic_busy / logic_idle, hbm_dyn = HBM read power while the FULL engine is busy
    (energy per run = hbm_dyn x busy time of the k = 1 run: same bytes per batch at every B), hbm_static = refresh.
    logic_frac: logic power for b / 7.5 dies (a logic chip sized to the need) instead of whole dies.
    bank_scale: multiplies every bank component (for break-even searches). over: see bank_parts."""
    parts, static = bank_parts(level, over)
    parts = {k: v * bank_scale for k, v in parts.items()}
    bank_busy = sum(parts.values())
    bank_idle = sum(v if k in static else IDLE_FRAC * v for k, v in parts.items())
    nl = (b / 7.5 if b < 90 else 8) if logic_frac else n_logic(b)
    return dict(banks_busy=b * bank_busy, banks_idle=b * bank_idle, logic_busy=nl * val("p_die", level),
                logic_idle=nl * val("p_die_idle", level), n_logic=nl,
                hbm_dyn=val("e_hbm_bit", level) * 8 * STORE_BW * val("store_duty", level),
                hbm_static=N_STACKS * val("p_hbm_idle_stack", level))


def busy_idle(b, level="central", logic_frac=False):
    """(busy W, gated idle W) for printing; HBM read power scaled by B / 90 (same bytes over a longer busy time)."""
    e = engine_power(b, level, logic_frac)
    busy = e["banks_busy"] + e["logic_busy"] + e["hbm_static"] + e["hbm_dyn"] * min(1.0, b / 90)
    return busy, e["banks_idle"] + e["logic_idle"] + e["hbm_static"]


if __name__ == "__main__":
    print(f"one bank: {MAC_PER_S_BANK:.3g} MAC/s, weight rewrite {F_W / 1e6:.1f} MHz, {I_ROW * 1e3:.1f} mA per row, "
          f"links {TILE * BAUD * LINK_BITS / 1e12:.0f} Tb/s")
    for level in LEVELS:
        parts, static = bank_parts(level)
        tot = sum(parts.values())
        print(f"\n{level}: one bank busy {tot:6.1f} W = {tot / MAC_PER_S_BANK * 1e12:.3f} pJ/MAC; static (gated idle) "
              f"{sum(parts[k] for k in static):.1f} W; converters (DAC + ADC) {parts['dac'] + parts['adc']:.0f} W "
              f"= {(parts['dac'] + parts['adc']) / tot:.0%}")
        for k, v in sorted(parts.items(), key=lambda kv: -kv[1]):
            print(f"   {k:13s} {v:7.2f} W  {v / MAC_PER_S_BANK * 1e12:.4f} pJ/MAC" + ("  (static)" if k in static else ""))
    print("\nengine power (kW): busy / idle gated (banks, logic, HBM at busy)")
    for b in (90, 45, 23, 12, 6, 3, 2):
        cells = []
        for level in LEVELS:
            busy, idle = busy_idle(b, level)
            e = engine_power(b, level)
            cells.append(f"{level} {busy / 1e3:6.2f} / {idle / 1e3:5.2f} (banks {e['banks_busy'] / 1e3:.2f}, "
                         f"logic {e['logic_busy'] / 1e3:.2f}, hbm {(e['hbm_static'] + e['hbm_dyn'] * min(1, b / 90)) / 1e3:.2f})")
        print(f"  B={b:2d} ({n_logic(b)} dies, {N_STACKS} stacks): " + " | ".join(cells))
    # trade-offs at the clock that keeps the output error of the quality runs' design point
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import noise3

    target = noise3.terms(TILE, BAUD)["total"]

    def equal_noise_clock(**kw):
        lo, hi = 1e9, 400e9
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if noise3.terms(TILE, mid, **kw)["total"] > target else (mid, hi)
        return lo

    print(f"\nTrade-offs, central parts otherwise. Clock = where noise3.py gives the design point's output error "
          f"({target:.2f} V0: 170 GBd, R 0.81 A/W, 125 mW per input, no DAC error); the DAC coefficient is the "
          f"noise model's 16-input-tile fit, not yet checked by a 48 x 48 quality run.")
    print(f"  DAC band-averaged ENOB of the imec DAC over 0-85 GHz: {dac_band_enob():.2f} bit; e_dac at 8 / 7 / 6 ENOB "
          f"= {e_dac_at(8) * 1e12:.1f} / {e_dac_at(7) * 1e12:.1f} / {e_dac_at(6) * 1e12:.1f} pJ")
    base_parts, _ = bank_parts("central")
    base_pj = sum(base_parts.values()) / MAC_PER_S_BANK * 1e12
    rows = [("design point as modeled (8-ENOB DAC, 170 GBd)", {}, BAUD),
            ("8-ENOB DAC at its equal-error clock", {}, equal_noise_clock(dac_enob=8)),
            ("7-ENOB DAC", {"e_dac": e_dac_at(7)}, equal_noise_clock(dac_enob=7)),
            ("6-ENOB DAC", {"e_dac": e_dac_at(6)}, equal_noise_clock(dac_enob=6)),
            ("one 0.5 A/W high-current diode per side, 125 mW, 8-ENOB DAC", {"p_wg": 0.125},
             equal_noise_clock(R=0.5, dac_enob=8)),
            ("one 0.5 A/W diode per side, 125 mW, 7-ENOB DAC", {"p_wg": 0.125, "e_dac": e_dac_at(7)},
             equal_noise_clock(R=0.5, dac_enob=7)),
            ("3 detector pairs + TIAs per row, 0.81 A/W at 8.4 mA each, 125 mW", {"pd": (0.81, 2.0), "p_wg": 0.125,
             "p_tia": 3 * 0.0345}, equal_noise_clock(i_n=noise3.BEST["i_n"] * 3 ** 0.5, dac_enob=8)),
            ("8 detector pairs + TIAs per row, 3.2 mA each (1/3 of saturation)", {"pd": (0.81, 2.0), "p_wg": 0.125,
             "p_tia": 8 * 0.0345}, equal_noise_clock(i_n=noise3.BEST["i_n"] * 8 ** 0.5, dac_enob=8)),
            ("held-level weight driver, 30% (not measured)", {"cell": ("held", 0.30)}, BAUD),
            ("lumped weight cells (70 ps not shown)", {"cell": ("lumped", None)}, BAUD)]
    print(f"  {'variant':66s} {'clock':>9s} {'bank W':>8s} {'pJ/MAC':>7s} {'vs design':>9s}  biggest parts (W)")
    for name, over, f in rows:
        parts, _ = bank_parts("central", over, f)
        tot = sum(parts.values())
        pj = tot / (CELLS * f) * 1e12
        top = ", ".join(f"{k} {v:.0f}" for k, v in sorted(parts.items(), key=lambda kv: -kv[1])[:4])
        print(f"  {name:66s} {f / 1e9:5.0f} GBd {tot:8.0f} {pj:7.3f} {pj / base_pj:9.2f}  {top}")
