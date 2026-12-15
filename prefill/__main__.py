"""Run the prefill analysis or change the clock at a fixed channel split."""
import argparse
import math
from pathlib import Path

from audit.common import verify
from audit.runner import run
from .study import STUDIES, inspect


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="Write the complete prefill study to this folder")
    mode.add_argument("--rows", type=int, choices=[128, 256, 512, 1024, 2048],
                      help="Inspect a calibrated prompt size")
    cli.add_argument("--share", type=int, metavar="PCT", help="GPU percentage in steps of five, default 20")
    cli.add_argument("--baud", type=float, nargs="+", metavar="GBD", help="Projected clocks, default 15.3")
    cli.add_argument("--link", type=float, metavar="GBPS", help="GB/s per direction, default 450")
    args = cli.parse_args(argv)
    if args.rows is None and any(x is not None for x in (args.share, args.baud, args.link)):
        cli.error("For a design change, set --rows to a calibrated prompt size")
    if args.share is not None and args.share not in range(0, 100, 5):
        cli.error("Choose 0 to 95 percent GPU in steps of five to leave an external branch")
    link = 450.0 if args.link is None else args.link
    rates = args.baud or [15.3]
    if not all(math.isfinite(v) and v > 0 for v in rates + [link]):
        cli.error("Clock and one-way bandwidth must be finite and positive")
    print(f"Verified {verify()} input and implementation files.")
    if args.rows:
        inspect(args.rows, 20 if args.share is None else args.share, rates, link)
    else:
        run(STUDIES, args.out, "prefill_study")


if __name__ == "__main__":
    main()
