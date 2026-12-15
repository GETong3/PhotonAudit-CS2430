# Reproducing the comparisons

Run commands in the repository root. The CPU path was tested with CPython 3.13.9, NumPy 2.3.5 and SciPy 1.16.3. Only the numerical receiver and optional confidence interval need those packages.

## Choose a part

| Start in the repository root | Where to look |
| --- | --- |
| `python -m decode --out build/decode` | [GPU baseline, optical settings and small batches](../decode/README.md). Open `build/decode/roofline.svg`, `decode.svg` and `dispatch.svg`. |
| `python -m prefill --out build/prefill` | [Block boundary, server and action results](../prefill/README.md). Open `build/prefill/boundary.svg`, `prefill.svg`, `quality.svg` and `replay.html`. |

Each command verifies the input hashes, writes the corresponding `*_study.json` and exports the tables behind the figures. To inspect just one batch or one block, use `python -m decode --rows 1 15 17` and `python -m prefill --rows 2048 --share 20 --baud 5 5.03 15.3`.

## 1. Recover the reported numbers

```sh
python -m audit all --out build
python -m unittest
```

`build/all.json` records every study. Named tables and figures use the same in-memory results. [Paper tables](tables.md) shows the generated values. The LaTeX rows in `build/table1.tex` through `build/table3.tex` can go directly into the report. Table 1 uses relative perplexity from the change in mean negative log likelihood. Table 2 divides the reference by the schedule with a one-token read floor. Table 3 reconstructs the rate and latency of each policy from the 32B AgentX job at 32 clients. It uses relative timestamps and the difference of two server counter snapshots. The [test](../tests/test_tables.py) changes one queue counter in memory to ensure that only one printed value moves.

The six SVGs reproduce the comparisons with larger labels for a code walk. The paper also uses a measured pulse excerpt, schematics and plots that combine multiple sources. The following index maps each figure to the closest numerical check.

| Paper | Evidence in this checkout |
| --- | --- |
| Figure 1 · GPU bottlenecks | [RTX 5090 roofline](roofline.svg) and [kernel calculations](../audit/baseline.py) |
| Figure 2 · Optical settings | [Receiver summaries and clock selection](device.md#selecting-a-readout), `baseline_analog.csv`, `baseline_power.csv` and `all.json` under `baseline.protected` |
| Figure 3 · Decode placement | [Mask and bandwidth control](decode.svg), `decode_pairs.csv` and [RTX block timings](../data/decode/rtx_blocks.csv) |
| Figure 4 · Batch limit | [Gate/up timings](dispatch.svg) and `routing_policy.csv` |
| Figure 5 · Transfers | [MLP service equation](../runtime/prefill/tp_service.py) and the `price` command below |
| Figure 6 · Rate budget | [Block split](boundary.svg), `boundary_thresholds.csv` and `device_clocks.csv` |
| Figure 7 · Service | [Matched windows](prefill.svg) and `replay.html` |
| Figure 8 · Actions | [Paired intervals](quality.svg), `quality_chat.csv` and `quality_long_kl.csv` |

Each comparison can also run on its own.

| Command after `python -m audit` | Quantity to inspect | Check on a clean checkout |
|---|---|---|
| `baseline --out build` | Kernel shapes and held-out readouts | 3,606 timings, 66 shapes, confirmed clocks of 110 and 140 GBd. |
| `tiles` | Digit and one-read programs on matched V rows | 0.712% digit RMS error. The best single-read control has 2.532% pooled error. |
| `decode --out build` | Decisions in `decode.svg` and compute in `decode_coverage.csv` | 37 attention output, 44 gate/up, 63 down. The QKV projection stays on the GPU. |
| `routing --out build` | Compare selected and captured groups | 58 eligible pairs, 15 present at the captured sizes. |
| `boundary --out build` | Hold a 20% GPU share at 2,048 prompt rows | The minimum clock for twice the native MLP rate is 5.026 GBd rounded up. |
| `device` | Required ADC half-range and clock at a given loss | Gate/up needs 24 product units. With 7.43 effective bits this consumes over five times the variance budget. |
| `layer` | Isolated layer compute, logic and memory limits | Look for a change from a weight-read limit in decode to a compute limit on a 2,048-token chunk. |
| `prefill --out build` | `prefill_cells.csv` and `prefill.svg` | 12 matched cells. For 32B AgentX with 32 clients, 85,108 output tokens and a rate ratio of 2.488. |
| `trace --out build` | Open `build/replay.html` offline. Use Play or drag the time slider. | 9,312 requests across 90 windows. Heads has shorter time to first token for 128 of 128 matched calls in the 32-client 32B AgentX run. |
| `quality --out build` | `quality_actions.csv` and `quality.svg` | 32B prefill difference +0.75 percentage points. Its paired interval runs from −1.41 to +2.87. |
| `controls` | Bound each call by its one-token H200 profile | For 32B the modeled projection speedup is 1.04× at one row and 2.15× at 2,048 rows. |
| `energy` | Measured board energy and external power assumptions | 32B AgentX, 32 clients, 6.482 board J/output token and 50.001 J/output token charging only busy engine time. |
| `systems` | Longer trace with different placements | 32B AgentX at 32 clients gives 133.775 and 133.290 output tokens/s for optical and digital prefill. |

Two small checks illustrate the limits of a single number. The `tiles` command pools 325,170 scope samples from ten held-out traces and reports per-trace correlation separately. The `decode` command follows one layer across twelve token positions, then checks a different, 32-question ARC replay. All 32 choices match the reference even though four of 288 vocabulary decisions change.

The study commands pair exported measurements, evaluate equations and reduce saved trials. An H200 did the original service work. No new inference job starts when a reader runs this table. See [data lineage](../data/README.md) for each denominator.

## 2. Run the receiver on new inputs

```sh
python -m pip install -r requirements.txt
python optics/project.py --samples 48 --csv build/rows.csv
python optics/project.py --samples 48 --noise-seed 22033
python optics/project.py --samples 48 --suppress-noise
python -m audit.bootstrap
```

The first numerical run uses independent seeds for a 20 × 16 weight matrix, 112 calibration inputs and 48 test inputs. See [execute](../optics/project.py). It programs 14 outputs of a 16 × 16 tile, leaves two ports at zero, and uses six electronic rows. Each signed product goes through the 20 GBd receiver and ADC. Pilot means and slopes restore each row. A float64 product supplies the reference. The CSV gives the individual values, including the electronic branch.

With the tested libraries we obtain 672 active dot products, 10,752 active signed conversions, zero clipped codes, 1.6832% optical error and 1.4274% assembled error. Small numerical differences across FFT implementations are possible. Turning noise off affects the test pass only. Pilot error, finite quantization and the causal response remain. This example tests the optical math independently of Qwen3 weights and the 48-input design.

The bootstrap resamples 187 chat sequences and 64 WikiText sequences separately with replacement in each of 5,000 draws. It takes the ratio of summed KL values on the same positions, yielding 0.4824 with a 95% interval of about 0.472–0.493. The action study uses its own session resampling procedure.

## 3. Change the machine

```sh
python -m audit price --tokens 2048 --baud 15.3 --link 450
python -m audit price --tokens 2048 --baud 39.6 --link 450
python -m audit price --tokens 2048 --baud 15.3 --link 900
python -m audit.threshold --baud 15.3
python -m audit.threshold --baud 15.3 --mw 50
```

`price` sends every projection row to the modeled engine and keeps attention outside the example. It uses [the same service functions as the GPU hook](../runtime/prefill/tp_service.py). Compare the core, weight and link columns. The sum of separately returned projections is 1,380 μs at the starting point. One MLP partial reduces this to 678 μs. The recorded experiment also includes GPU shares, attention, cache updates, launch and queuing.

The last two commands invert the clock equation. On the 47-crossing path at 125 mW, 32B requires about 9.425 effective bits under the mean criterion and 9.725 to cover every class. At 50 mW the analog terms alone prevent 15.3 GBd on that path.

## 4. Inspect the original hooks

The [GPU guide](gpu.md) gives a Linux launch plan. [Measurement](measurement.md) explains what the timing and generation experiments share and where they differ. [Device assumptions](device.md) describes the forward and inverse clock calculations. To see an input guard fire without changing a source file, run `python -m unittest tests.test_audit.Prefill.test_mismatched_prompt_count -v`. The test changes a count in memory and passes only when the comparison rejects it.
