"""Choose ADC ranges from readout tails, then solve for the highest feasible clock."""
from device import noise5_r as clock

from .common import index, require, rows


def select_ranges(records, tolerance=1e-4):
    diagnostics = [r for r in records if r["job"] in {"197759", "198773"}]
    samples = index(diagnostics, "model", "cls")
    result = {}
    for op in clock.R_CLASS:
        selected = []
        for model in ("8b", "32b"):
            row = samples[model, op]
            choices = sorted(int(k[8:]) for k in row if k.startswith("rate_gt_"))
            feasible = [n for n in choices if float(row[f"rate_gt_{n}"]) < tolerance]
            require(feasible, f"No range covers {op} on {model}")
            selected.append(feasible[0])
        result[op] = max(selected)
    return result


def clocks(crossings, bits, input_mw=125.0):
    """One clock per bank. Strict covers each class, weighted covers the mean."""
    n4 = clock.n4
    loss_db = n4.path_db(groups=12, crossings=crossings, mux=n4.MUX_DB[12] + n4.EDGE_DB[12])
    kw = dict(R=n4.R_TFLN, eta=n4.db(loss_db), n_rx=12, P_wg=input_mw/1000)
    results = []
    for model in ("8B", "32B"):
        solved = clock.isi_clocks(kw, clock.FC_SLOW, model, bits)
        values = {k: solved[k] / 1e9 if solved[k] is not None else None
                  for k in ("strict", "average", "r4")}
        results.append(dict(model=model, crossings=crossings, loss_db=loss_db,
                            enob=bits, input_mw=input_mw, **values))
    return results


def study():
    ranges = select_ranges(rows("quality/ranges"))
    require(ranges == clock.R_CLASS, "Update the clock solver with the new readout ranges")
    adc = {str(bits): {op: clock.n4.adc(r, bits)/clock.T for op, r in ranges.items()}
           for bits in (7.43, 9.4)}
    solved = [row for power in (125.0, 50.0) for crossings in (47, 3) for bits in (9.4, 7.43)
              for row in clocks(crossings, bits, power)]
    return dict(ranges=ranges, adc_budget=adc, clocks=solved)


def report(result):
    print("48-input readout | clipping below 1 in 10,000 in each calibration class")
    print("  Half-ranges:", ", ".join(f"{op} {r}" for op, r in result["ranges"].items()))
    print("  Gate/up quantization as a share of the error budget:")
    for bits, op in result["adc_budget"].items():
        print(f"    {bits:>4} ENOB   {op['gu']:.1%}")
    print("  Projected clocks at 9.4 ENOB (GBd), 12 detector pairs per row")
    print("  Input mW  Crossings    Loss      Model    Strict    Weighted")
    for a in result["clocks"]:
        if a["enob"] == 9.4:
            print(f"    {a['input_mw']:>4.0f}       {a['crossings']:>3}      {a['loss_db']:.2f} dB"
                  f"     {a['model']:>3}      {a['strict']:>5.1f}        {a['average']:>5.1f}")
