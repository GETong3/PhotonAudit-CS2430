"""One short route from released data to the comparisons in the paper."""
import argparse
import json
from pathlib import Path

from . import controls, decode, device, energy, figures, layer, prefill, quality, systems, tiles
from . import playback, tables, trace
from .common import rows, verify, write_table

STUDIES = {"tiles": tiles, "decode": decode, "device": device, "layer": layer, "prefill": prefill, "trace": trace,
           "quality": quality, "systems": systems, "controls": controls, "energy": energy}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", nargs="?", default="all",
                     choices=["all", "verify", "price", *STUDIES])
    cli.add_argument("--out", type=Path, help="Write JSON, CSV and matching SVG figures")
    cli.add_argument("--baud", type=float, default=15.3, help="price: symbol rate (GBd)")
    cli.add_argument("--link", type=float, default=450, help="price: one-way bandwidth (GB/s)")
    cli.add_argument("--tokens", type=int, default=2048, help="price: prompt rows")
    args = cli.parse_args()
    print(f"Verified {verify()} input and implementation files.")
    if args.study == "verify":
        return
    if args.study == "price":
        result = prefill.layer("32B", args.tokens, args.baud, args.link)
        print(f"Endpoint model | 32B | {args.tokens} rows | {args.baud:g} GBd | {args.link:g} GB/s one way")
        print("Times in us. Work is the slower of compute and the weight read.")
        print("Call               Link in    Core    Feed   Link out   Sync    Total")
        for name, p in result["calls"].items():
            print(f"{name:17s} {p['link_in']:7.2f} {p['core']:7.2f} {p['feed']:7.2f}"
                  f"  {p['link_out']:8.2f} {p['sync']:6.2f} {p['total']:8.2f}")
        print(f"Projection-only layer: {result['layer_rows']:.2f} us separate, "
              f"{result['layer_mlpblock']:.2f} us with one MLP partial")
        return
    if (args.baud, args.link, args.tokens) != (15.3, 450, 2048):
        cli.error("Use 'price' for model interventions. Recorded runs are fixed.")
    results = {}
    for name, module in STUDIES.items():
        if args.study not in ("all", name):
            continue
        print()
        results[name] = module.study()
        module.report(results[name])
    if args.out:
        folder = args.out
        folder.mkdir(exist_ok=True, parents=True)
        out = folder / f"{args.study}.json"
        out.write_bytes((json.dumps(results, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        for name, result in results.items():
            for kind, values in result.items():
                if isinstance(values, list):
                    write_table(folder / f"{name}_{kind}.csv", values)
        if "trace" in results:
            playback.write(folder / "replay.html")
            print("Interactive H200 trace:", folder / "replay.html")
        if "decode" in results:
            figures.decode(rows("decode/admission"), results["decode"], folder / "decode.svg")
        if "prefill" in results:
            figures.prefill(results["prefill"]["cells"], folder / "prefill.svg")
        if "quality" in results:
            figures.quality(results["quality"]["actions"], folder / "quality.svg")
        if args.study == "all":
            tables.write(results, folder)
            print(f"\nReport tables: {folder / 'tables.md'} and table1.tex to table3.tex")
        print(f"Results written to {folder}")


if __name__ == "__main__":
    main()
