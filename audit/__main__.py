"""Reproduce all results, run one comparison or change a service parameter."""
import argparse
from pathlib import Path

from decode.study import STUDIES as DECODE
from prefill.study import STUDIES as PREFILL
from . import prefill
from .common import verify
from .runner import run

STUDIES = {**DECODE, **PREFILL}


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
    run(STUDIES if args.study == "all" else {args.study: STUDIES[args.study]}, args.out, args.study)


if __name__ == "__main__":
    main()
