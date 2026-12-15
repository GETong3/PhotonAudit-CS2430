"""Invert the equal-error model to obtain a receiver specification, in effective bits."""
import argparse
from math import isfinite

from .common import require, verify
from .device import clocks


def required_bits(target, crossings=47, mw=125, model="32B", rule="strict"):
    """Minimum ENOB for a positive symbol rate. Return None if even an ideal ADC is too slow."""
    require(isfinite(target) and target > 0, "Specify a finite positive rate in GBd")
    require(0 <= crossings <= 47, "Path outside a 48-input tile")
    require(mw > 0 and isfinite(mw), "Input power must be finite and positive")
    require(rule in {"strict", "average"} and model in {"8B", "32B"}, "Unknown constraint")

    def feasible(bits):
        row = clocks(crossings, bits, mw)[int(model == "32B")]
        rate = row[rule]
        return rate is not None and rate >= target

    low, high = 1.0, 32.0
    if not feasible(high):
        return None
    for _ in range(22):
        mid = (low + high) / 2
        if feasible(mid):
            high = mid
        else:
            low = mid
    return high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baud", type=float, default=15.3, help="Target rate in GBd")
    parser.add_argument("--mw", type=float, default=125, help="Input power per waveguide")
    args = parser.parse_args()
    verify()
    print(f"Receiver target: {args.baud:g} GBd, {args.mw:g} mW per input | 48 inputs, 12 detector pairs")
    print("Minimum effective bits for the modeled noise budget")
    print("Layout    Model   Per class     Weighted")
    for crossings, path in ((47, "Row end"), (3, "Interior")):
        for model in ("8B", "32B"):
            ns = [required_bits(args.baud, crossings, args.mw, model, r) for r in ("strict", "average")]
            fields = [f"{v:.3f}" if v is not None else "unreachable" for v in ns]
            print(f"{path:<10}{model:5s}   {fields[0]:>9}  {fields[1]:>11}")
    print("These are design requirements. They do not establish model accuracy or hardware feasibility.")


if __name__ == "__main__":
    main()
