"""Compute a mixed 20-row projection from deterministic public operands on a CPU."""
import argparse
import csv
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import sys

# The small FFTs and matrix products in the receiver benefit from a single BLAS thread.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
OPTICS = HERE
sys.path.insert(0, str(OPTICS))
from grouped_paired import currents, readout
from grouped_physics import read_cfg
from replay import normalized


def verify_source():
    receipt = OPTICS / "sources.sha256"
    for entry in receipt.read_text().splitlines():
        digest, name = entry.split()
        if name.startswith("photonaudit/"):
            if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"receiver source differs from the cluster experiment: {name}")


def digital_to_optical(x, weights, cfg, seed, phase):
    # Four repeated commands establish history before the first scored sample.
    commands = np.concatenate([np.repeat(x[:1], 4, axis=0), x])
    parts = currents(commands, weights, cfg, seed, phase)
    converted, clips = readout(parts)["G1"]
    return converted[4:], clips[4:]


def execute(args):
    verify_source()
    cfg = replace(read_cfg(), reference_delay_s=0, sample_phase=0)
    # Most frequent independently selected phase in the 42 hardware-model calibration tiles.
    phase = 1.075
    weights = np.random.default_rng(12031).normal(0, 0.25, (20, 16))
    heldout = np.random.default_rng(12032).normal(0, 1, (args.samples, 16))
    keep, active = 6, 14
    optical_weights, weight_scale = normalized(weights[keep:], 255)
    # The physical primitive computes one 16x16 tile. Two unused output ports are zero programmed.
    resident = np.vstack([optical_weights, np.zeros((16 - active, 16))])
    pilot = np.random.default_rng(12033).uniform(-1, 1, (112, 16))
    pilot = np.rint(1023 * pilot) / 1023
    measured, _ = digital_to_optical(pilot, resident, cfg, 22031, phase)
    target = pilot @ optical_weights.T
    centered = target - target.mean(axis=0)
    gain = (centered * (measured[:, :active] - measured[:, :active].mean(axis=0))).sum(axis=0) / (centered**2).sum(axis=0)
    if np.any(gain < 0.4):
        raise ArithmeticError("pilot gain outside the qualified range")
    zero = measured[:, :active].mean(axis=0) - gain * target.mean(axis=0)
    commands, input_scale = normalized(heldout, 1023)
    if args.suppress_noise:
        cfg = replace(cfg, noise=replace(cfg.noise, shot=False, thermal=False, rin=False, phase=False,
                                         tx_jitter=False, rx_jitter=False))
    values, clipped = digital_to_optical(commands, resident, cfg, args.noise_seed, phase)
    simulated = ((values[:, :active] - zero) / gain) * input_scale * weight_scale[:, 0]
    reference = heldout @ weights.T
    assembled = np.concatenate([heldout @ weights[:keep].T, simulated], axis=1)
    residual = assembled - reference
    def relative(diff, ref):
        return 100 * np.linalg.norm(diff) / np.linalg.norm(ref)
    returned = args.samples * active
    print(f"{args.samples} inputs x 16 coordinates -> 20 projection rows")
    print(f"6 rows computed electronically in float64; 14 rows pass through the simulated receiver")
    print(f"20 GBd; 16 signed product ADC reads per row; 112 independent pilot commands")
    print(f"Physical receiver dots: {returned}. Active signed conversions: {returned * 16}.")
    print(f"Saturated active ADC codes: {int(clipped[:, :active].sum())}")
    print(f"Optical rows: {relative(residual[:, keep:], reference[:, keep:]):.4f}% normalized RMS error")
    print(f"Assembled projection: {relative(residual, reference):.4f}% normalized RMS error")
    print(f"First optical output: ideal {reference[0, keep]:+.5f}, simulated {assembled[0, keep]:+.5f}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["input_index", "row", "branch", "ideal", "computed"])
            for t in range(args.samples):
                for row in range(len(weights)):
                    writer.writerow([t, row, "digital" if row < keep else "optical", reference[t, row], assembled[t, row]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=48, choices=range(1, 257), metavar="1..256")
    parser.add_argument("--noise-seed", type=int, default=22032)
    parser.add_argument("--suppress-noise", action="store_true", help="turn off stochastic test terms with pilot and ADC fixed")
    parser.add_argument("--csv", type=Path, help="write the numerical values after the demonstration")
    execute(parser.parse_args())
