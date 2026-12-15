# 2 · Prefill with a faster array

[Overview](../README.md) · [Previous: decode](../decode/README.md) · [Inputs](../data/README.md#prefill)

A 2,048-token prompt reuses each weight many times. Assigning 80% of one Qwen3-32B feed-forward block to the eight small banks from the decode timing study would require **15.73 ms of arithmetic alone**. The H200 runs the entire FP8 block in **1.43 ms**. We use that difference to size a future processor and decide what to keep on it.

```sh
python -m prefill --out build/prefill
python -m prefill --rows 2048 --share 20 --baud 5 5.03 15.3
```

Run from the repository root. The first command follows the [full study](study.py). The second changes the clock while holding the GPU share at 20%. Try `--link 225` to halve the bandwidth in each direction. The GPU recordings stay fixed.

## How fast must a block run?

![Projected external rate thresholds compared with an H200 feed-forward block](../docs/boundary.svg)

[The sweep](boundary.py) combines [110 H200 calibration records](../data/prefill/mlp_calibration.csv) with the service model used in the server. It checks 21 GPU shares at each of five prompt lengths. Every length also has a separate full-GPU measurement. At 2,048 rows and 15.3 GBd, the best split retains 20% of the channels. The measured GPU branch takes 298.48 μs and the projected external branch takes 299.81 μs.

The model assumes 90 banks of 48 × 48 cells, 22 TB/s of private bandwidth, 450 GB/s in each direction and 2.5 μs of control time. Fix the split and invert the timing equation. The projected block needs about **2.33 GBd for parity** and **5.03 GBd for twice the H200 rate** under ideal overlap. This comparison excludes extra join time. [Receiver limits](../docs/device.md) independently test the clock against conversion precision and path loss.

## What stays on the array?

| Decision | Implementation | Check |
| --- | --- | --- |
| Keep the wide tensors local | [Tile waves and transfers](../runtime/prefill/tp_service.py) | With all channels external, keeping gate, up and down together returns a single 21 MB partial instead of a 210 MB activation followed by a 105 MB transfer back. |
| Combine the partials | [One-block GPU experiment](../experiments/mlp_join.py) | On 96 inputs the RTX 5090 computes both BF16 partials. Adding the second cuts relative RMS error from 80.21% to 0.34%. A separate 2,048-row graph uses a precomputed partial. |
| Keep whole attention heads together | [vLLM hook](../runtime/prefill/tp_plugin.py) · [Device timer](../runtime/prefill/device_wait.py) | Heads returns one output partial plus new keys and values for later decode. The GPU waits for the second stream before addition. |
| Check the role of bandwidth | [Read floor](../audit/controls.py) | Enforcing a one-token read time on each group leaves 1.04× at one row and 2.15× at 2,048 rows in the projection model. This estimate scales BF16 profiles and omits online quantization. |

## What does the server gain?

![H200 output rates across models, workloads and concurrency](../docs/prefill.svg)

[Reconstruct](../audit/trace.py) 9,312 requests from 90 windows. [Compare](../audit/prefill.py) placements on the same clients and lengths. The H200 runs retained FP8 kernels. A CUDA timer prices the external branch on batches containing prefill work, including any decode rows scheduled with them. Pure decode batches use native FP8 graphs.

For 32B AgentX at 32 clients, moving from GPU only to split projections to whole heads changes output rate from **28.36 → 35.93 → 70.56 tokens/s**. All 128 requests get their first token sooner with Heads than with Split. Open `build/prefill/replay.html` to follow individual clients or [inspect Table 3](../docs/tables.md). On SWE, more of each prompt is already cached. Heads gives 1.16× at the same load.

## Do model decisions survive?

[The action test](../audit/quality.py) compares tool names and normalized arguments with BF16 on 2,000 SWE contexts. It uses an independent noise proxy and BF16 decode. The change in agreement relative to FP8 prefill is +2.10 points on 8B and +0.75 on 32B. Both paired intervals clear the −3 point margin. Extending the same perturbation to every decode projection misses the margin on both models. See [action intervals](../docs/quality.svg) and the [generation protocol](../docs/measurement.md#numerical-comparisons).

The [separate capacity study](../audit/systems.py) compares a digital design at matched memory and link resources. The [energy calculation](../audit/energy.py) reuses the H200 service windows and combines measured board energy with projected device power.

[GPU experiments](../docs/gpu.md) · [Numerical evidence](../data/README.md#quality) · [All reproduction commands](../docs/reproduce.md)
