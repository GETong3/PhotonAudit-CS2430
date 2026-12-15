# Receiver design and device assumptions

A signed multiplication can be read at full precision only if the receiver resolves the resulting current. [Hu et al.](https://doi.org/10.1038/s41467-025-62635-8) and [Ren et al.](https://arxiv.org/abs/2609.27709) motivate different physical arrangements of parallel channels. This repository uses two models at different scales.

## Selecting a readout

[The baseline calculation](../audit/baseline.py) uses three independent checks. Run `python -m audit baseline --out build` and `python -m audit tiles` from the repository root.

1. **Transfer the pulse fit.** Ten training traces provide a common template for an 11.8 GHz receiver. Each new acquisition contributes 128 pilots to align its gain, baseline and delay. Across 38,370 subsequent periods in ten test traces, pooled RMS error falls from 11.69 to 8.70 mV. The public [acquisition summaries](../data/decode/pulses.csv) retain the counts and residuals required for that comparison.
2. **Pick the analog clocks.** A [reported electro-optic response](https://doi.org/10.5281/zenodo.18168790) provides a reference for the modeled 100 GHz pole and equalizer. In the Llama-8B first value projection, preserve a 1.6% guard inside a 2% RMS screen. Step down one point from the end of the contiguous passing region at 115 GBd for L16 and 150 GBd for P256. Confirm 110 and 140 GBd on held-out inputs with a ±0.50 V drive limit. For the separate power test, take the population standard deviation of `(simulated − ideal) / 2` across 4,096 matched normalized dot products. At 80 GBd, 32 sources at 29 or 58 mW serving 16 dots per symbol launch 0.725 or 1.450 pJ per dot at full occupancy.
3. **Price protected digits.** A 10-bit activation and an 8-bit weight use 80 pairs. Repeating six leading pairs twice more adds 12 observations. Guards add 32, for 124 slots. Screen each response separately. Require a peak drive no greater than 1.25 V, detector current no greater than 2.997 mA, zero current-limit hits, zero decision errors and a normalized half-eye of at least 0.20. The largest observed drive and current across both sweeps were 1.125 V and 1.871 mA. Keep 10% reserve below each response’s ceiling, cap the clock at 300 GBd and require a half-eye of 0.35. The equalized response has a 280 GBd ceiling. The fastest remaining setting is 240 GBd, or 1.935 billion protected words per second per cell.

The bench captures establish a waveform reference. High-rate clocks, digit decisions and source-power sweeps are simulations. The grouped readout below serves a separate Qwen3 study.

## Waveform experiment

[optics/project.py](../optics/project.py) drives a causal, sampled 16 × 16 receiver. [grouped_paired.py](../optics/grouped_paired.py) constructs currents and digitizes them. The two propagation sources are checked against [their digests](../optics/sources.sha256). Independent pilots estimate a gain and offset for each of 14 active rows, then held-out commands pass through the calibrated transfer. The output error is the L2 norm of the residual divided by the L2 norm of the floating-point reference. The six electronic rows use the same input. Reporting both errors makes the denominator visible.

## A 48-input design target

The larger prefill study asks how fast a group of 48 products could be read as one sum. Twelve balanced detector pairs serve four wavelengths each. In the model the analog receiver combines their outputs before conversion. A bank has 48 outputs. The projected system uses 90 banks. Their ideal arithmetic ceiling is 90 × 48 × 48 × symbol rate in MAC/s. Actual service also pays for padding, control, memory, special functions and the link.

1. [noise3.py](../device/noise3.py) expresses shot, thermal, laser and conversion noise in full-scale product units. The shared sum has a wider range than a single product.
2. [noise4.py](../device/noise4.py) combines the component loss budget with detector grouping and intersymbol interference. With 47 crossings the modeled path loss is 8.48 dB. A layout with three crossings reduces it to 5.40 dB.
3. [noise5_r.py](../device/noise5_r.py) uses the smallest tested range whose empirical exceedance is below 0.01% for each operator class on both models. The measured tails are from **numerical model activations**. The ranges come from short chat and WikiText calibration. The ADC contribution in product units is `(2r)² / (12 × 4^b)` for half-range `r` and effective precision `b`. It grows quadratically with range. The strict rule checks each operator independently. The weighted rule averages by the number of readouts.
4. [threshold.py](../audit/threshold.py) reverses this relation with a bisection. For a requested clock, it asks if a bit depth gives enough margin after analog errors. It reports an unreachable target if even the high-precision limit fails.
5. [power_v4.py](../device/power_v4.py) extends [the reference power budget](../device/power_v3.py) with grouped detectors, conversion and accumulation. Its sensitivity bounds change component power independently of the GPU timing experiment.

| Parameter | Value used | Origin and interpretation |
|---|---|---|
| Optical input per waveguide | 125 mW, also 50 mW | The high case is a design assumption informed by the [link experiment of Feng et al.](https://arxiv.org/abs/2202.12739). The link power does not establish simultaneous delivery at every input. |
| Responsivity | 0.55 A/W | [Wei et al.](https://www.light-am.com/en/article/doi/10.37188/lam.2023.030) |
| Waveguide and combiner losses | Component budget | [Modulation](https://doi.org/10.1038/s41586-018-0551-y), [splitting](https://www.mdpi.com/2304-6732/11/1/60), [crossings](https://doi.org/10.1364/OL.485780), [wavelength routing](https://www.nature.com/articles/s41377-024-01506-1) |
| ADC comparator | 7.43 effective bits | Derived from a reported 46.5 dB SNDR at 24 GS/s for an [electronic converter](https://ieeexplore.ieee.org/document/10067793/) |
| ADC ceiling | 9.4 effective bits | [Zazzi et al., p. 5](https://arxiv.org/pdf/2004.05836) give a short-window, four-slice jitter limit. Their longer interval yields 7.4 bits. The joint design requires validation at its target sample rate. |
| Per-class half-ranges | 6, 6, 24, 16, 12, 8 | QKV, O, gate/up, down, QK and PV. See [range tails](../data/quality/ranges.csv). |
| Arithmetic comparator | 17.5 PFLOP/s peak FP8 | The projected [Rubin-class reference](https://www.nvidia.com/en-gb/data-center/vera-rubin-nvl72/) uses 70% efficiency in S4. The parameter is a design target. See [DIG.json](../data/systems/DIG.json). |

The nominal 15.3 GBd used for scheduling rounds a weighted operating point. At 9.4 effective bits the computed row-end values are 15.28 GBd for 8B and 15.15 GBd for 32B. Covering every class brings the clock to about 13 GBd. The 39.6 GBd setting also changes detector placement. The noise-only numerical proxy, per-class ADC experiment and time model answer related questions and must be reported separately.
