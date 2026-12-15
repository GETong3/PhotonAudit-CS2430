"""Run the decode analysis or inspect a set of H200 projection timings."""
import argparse
from pathlib import Path

from audit.common import verify
from audit.runner import run
from .routing import LAYERS
from .study import STUDIES, inspect


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="Write the complete decode study to this folder")
    mode.add_argument("--rows", type=int, nargs="+", metavar="M",
                      help="Inspect selected physical batch sizes, from 1 to 32")
    cli.add_argument("--group", choices=LAYERS, help="Projection to inspect, default gate_up_proj")
    args = cli.parse_args(argv)
    if args.rows is None and args.group:
        cli.error("--group needs --rows")
    if args.rows and not all(1 <= m <= 32 for m in args.rows):
        cli.error("Choose physical batch sizes from 1 through 32")
    print(f"Verified {verify()} input and implementation files.")
    if args.rows:
        inspect(args.group or "gate_up_proj", args.rows)
    else:
        run(STUDIES, args.out, "decode_study")


if __name__ == "__main__":
    main()
