# PhotonAudit

**GPU–Photonic Distributed Inference Across Decode and Prefill**

Tong Ge · Yichuan Xu · Brian Fan<br>
Harvard University · CS 2430 · Advanced Computer Networks

A decoder reads a large weight matrix to generate one token. A long prompt can reuse the same weights across thousands of tokens. We measured 3,606 projection calls on an RTX 5090. The median work per byte grew by a factor of 121 between decode and prefill. That changes which work is worth moving off a GPU.

![Measured RTX 5090 projection throughput versus arithmetic intensity, with separate clusters for decode and prefill](docs/roofline.svg)

| Follow the study | What we changed | What happened on Qwen3-32B |
| --- | --- | --- |
| **[1. Decode](decode/README.md)** | Let two stores supply different weight rows in parallel. Select a route for each batch size. | On two single-client SWE traces, H200 output throughput rose **16–17%**. The gain largely disappeared at 32 clients. |
| **[2. Prefill](prefill/README.md)** | Size a faster array. Keep the feed-forward intermediates and attention heads close to their weights. | On 32-client AgentX, H200 output throughput went from **28.36 to 70.56 tokens/s**. On SWE at the same load the gain was **1.16×**. |

An H200 runs the retained vLLM kernels. A concurrent CUDA timer represents the external processor, memory and link. The timings capture real scheduling and waits. We check numerical outputs in separate experiments. The [measurement protocol](docs/measurement.md) explains how the two sets of experiments fit together.

## Run either part

Start in the repository root with Python 3.10 or newer. Both paths work offline on a CPU with the standard library.

```sh
python -m decode --out build/decode
python -m prefill --out build/prefill
```

Start with [the routing map](docs/decode.svg) and [the batch timings](docs/dispatch.svg). Then compare [the minimum compute rate](docs/boundary.svg) with [the service results](docs/prefill.svg). Each folder under `build/` contains the underlying CSVs, a JSON summary and the figures for that part.

**For a short demonstration**, inspect three measured batches and move the modeled clock across the twofold threshold for a single feed-forward block.

```sh
python -m decode --rows 1 15 17
python -m prefill --rows 2048 --share 20 --baud 5 5.03 15.3
```

Open `build/prefill/replay.html` offline to watch 32 clients complete four calls each. At **20:10** the GPU, Split and Heads policies have completed 54, 66 and 128 requests. The power view shows H200 board draw over the same trace.

## Rebuild the paper tables and check the inputs

```sh
python -m audit verify
python -m audit all --out build
python -m unittest
```

The full run writes [all three tables](docs/tables.md), their LaTeX rows, six SVGs, `build/all.json` and `build/replay.html`. The [manifest](checksums.sha256) covers the numerical inputs and the runtime, device and optical implementations. The tests check pairing, trace order, coverage, missing observations and design thresholds.

## Where to look

| Question | Start here |
| --- | --- |
| How do measured kernels become a roofline? | [Operation and byte counts](audit/baseline.py) · [Recorded shapes](data/baseline/graph_kernels.csv) |
| What sets clock and power? | [Readout design and sources](docs/device.md) · [Waveform example](optics/project.py) |
| Which rows move, and when? | [Decode code walk](decode/README.md) · [GPU timer hook](runtime/decode/pa_timing.py) |
| Which blocks stay together? | [Prefill code walk](prefill/README.md) · [Service model](runtime/prefill/tp_service.py) |
| How do I reproduce or extend the work? | [CPU guide](docs/reproduce.md) · [GPU experiments](docs/gpu.md) · [Evidence index](data/README.md) |

## License and scope

The original project code is available under the [MIT License](LICENSE). The repository includes timing records, aggregate measurements and derived numerical results for reproducibility. Upstream datasets, model weights, software dependencies and publications retain their own terms. The release omits prompt text, checkpoints, private waveforms and cluster configuration.
