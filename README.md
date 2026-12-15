# PhotonAudit

**Which tensors should cross the link between a GPU and a photonic coprocessor?**

Tong Ge · Yichuan Xu · Brian Fan<br>
Harvard CS 2430 · Advanced Computer Networks

A GPU can read one set of weight rows while a second engine reads the rest. That helps a single decoder stream. A long prompt offers a different opportunity. The external engine can keep the attention intermediates and the wide MLP activations local. Only the values the GPU needs have to cross the link.

![The measured H200 service replay with a timed endpoint for SWE and AgentX](docs/prefill.svg)

On the 32-client AgentX replay, a Qwen3-32B server delivered **28.36 → 70.56 output tokens/s**. The same policy reached **1.16×** on SWE. These runs used a real H200 and a second CUDA stream that waited for the modeled device time. We assessed numerical quality separately by generating answers with perturbed computations.

## Run the study

From the repository root, use Python 3.10 or newer. The main analysis runs offline with the standard library on a CPU.

```sh
python -m audit verify
python -m audit all --out build
python -m unittest
```

Open `build/replay.html` to watch 32 clients finish four turns each. Choose **20:10**. At that elapsed time the GPU, Split and Heads have finished 54, 66 and 128 requests, respectively. Switch to **Power** to inspect H200 board draw over those same requests.

Open [the three paper tables](docs/tables.md), [the prefill comparison](docs/prefill.svg), [the decode map](docs/decode.svg) or [the action test](docs/quality.svg). The run above regenerates the tables and figures in `build/`, together with three LaTeX row files, CSV data and `all.json`. The SHA-256 manifest covers `data/`, `runtime/`, `device/` and `optics/`. The tests also check what happens when a trace, an interval or a token count changes.

To check why request order matters, run `python -m unittest tests.test_trace.RequestTrace.test_swapped_prompts_preserve_totals -v`. The test passes when the audit catches two exchanged prompt lengths even though their sum stays fixed. For an independent input check, [rebuild the six replay workloads from the public traces](docs/gpu.md#rebuild-the-replay-inputs) on a CPU.

## Change a design choice

```sh
python -m audit price --tokens 2048 --baud 15.3 --link 450
python -m audit price --tokens 2048 --baud 15.3 --link 900
python -m audit.threshold --baud 15.3 --mw 125
```

The first two commands double only the bandwidth in the service equation. Look at `gate_up_proj` and `mlp_block`. Returning a single partial sum cuts the output transfer from 466.03 to 46.60 microseconds at 450 GB/s. Changing bandwidth here leaves the recorded GPU measurements intact. The third command solves for the ADC precision needed to sustain the target rate.

To check a split on a real GPU, run [one Qwen3-32B MLP](experiments/mlp_join.py) with a local checkpoint. The [walkthrough](docs/gpu.md#check-one-mlp-on-a-single-gpu) explains the CUDA graph and the precomputed partial sum.

For a **new numerical experiment**, install the two optional packages in an isolated Python environment. The receiver forms optical currents, samples them, applies pilot calibration and joins the results to six digital rows. The example uses seeded operands and needs no model download.

```sh
python -m pip install -r requirements.txt
python optics/project.py --samples 48 --csv build/rows.csv
python -m audit.bootstrap
```

## Follow a result into the code

| Question | Entry point | What it computes |
|---|---|---|
| How does a result get into the report? | [comparisons](audit/tables.py) | Select both Llama models, apply the per-layer read floor comparison and join the matched H200 policies. |
| Which decoder calls move? | [screen and compile_mask](audit/decode.py) | Make the 144-call mask, charge each join and compare a matched digital engine. |
| What sets the device clock? | [select_ranges and clocks](audit/device.py) | Combine measured readout tails with the loss and noise model. |
| What crosses the link? | [mlp_block_parts and head_qkv_parts](runtime/prefill/tp_service.py) | Count bytes, tile waves, weight reads and synchronization. |
| Where do the streams meet? | [the vLLM hook](runtime/prefill/tp_plugin.py) and [the timer](runtime/prefill/device_wait.py) | Run the retained GPU work and join the side stream before the next dependency. |
| How do raw requests become a paper row? | [reconstruct](audit/trace.py) | Match 9,312 events by client and order. Recover the measured rates, waits and the counter window. |
| How are runs paired? | [compare](audit/prefill.py) | Match work within a job, then compute rate and time to first token for all 12 settings. |
| Does the model make the same call? | [action parser](runtime/swe_action_compare.py) and [decision rule](audit/quality.py) | Check normalized tool names and arguments. Apply the registered three-point margin. |
| Would a digital engine work? | [layer model](runtime/pa_engine.py), [controls](audit/controls.py) and [energy](audit/energy.py) | Compare the same link, a weight-read time floor and system joules per token. |

[Reproduction guide](docs/reproduce.md) · [Measurement protocol](docs/measurement.md) · [Evidence index](data/README.md) · [GPU experiment](docs/gpu.md) · [Device assumptions and sources](docs/device.md)

The repository contains the study code, selected implementations, request timings and aggregate measurements. Original trace text, model checkpoints and cluster configuration stay outside the release. The [reproduction guide](docs/reproduce.md) distinguishes fresh CPU computations, reanalysis of recorded runs and new hardware experiments.
