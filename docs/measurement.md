# From one projection to a request

We use three ways to test a placement. **Timing** runs a GPU server and substitutes a delay for the external worker. **Numerical replay** computes values and scores the resulting tokens or actions. **System simulation** changes capacity, engine types or workload duration. Keeping the three paths distinct lets us test scheduling on real hardware without claiming a complete optical server.

## Decode

1. The protected Llama program encodes products over 124 slots. Both 450-sequence test arms score 128 targets per sequence. A continuation-only change keeps prefix computation on the GPU. The all-position arm also changes the keys and values stored by the prompt. [Tile controls](../audit/tiles.py) reconstruct the local errors and relative perplexity. Perplexity belongs to the protected program. One-slot results use a small matched operator test.
2. [Selective Qwen3-32B placement](../audit/decode.py) tests attention output, gate/up and down in 64 layers. It reserves layer 63, rejects worst sampled row-group RMS error above 2%, checks SRAM address timing and requires a modeled join cost at most 95% of the parity-matched H200 call. Each candidate uses three contexts and 128 sampled rows per logical member. Layer 57 gate/up has twelve additional contexts and uses 4 GBd. Of 192 candidates, 43 fail the error screen and two fail address timing. The remaining 144 calls move the last 70% of output rows at physical decode size one. Only the full-trace simulator applies this exact policy to a serving workload.
3. The matched digital replay uses the same 144 calls and private 4.8 TB/s store. The fraction of the gain recovered is `(native_time / digital_time − 1) / (native_time / optical_time − 1)` when the optical gain is positive. The reported 97.2% uses the conservative overlap assumption on two single-client SWE traces. The [RTX 5090 fixture](../data/decode/rtx_blocks.csv) times graphs of the 192 candidate projections, with five replays per block and 11 blocks per arm. Its median omits attention and the rest of service.
4. The [H200 GPU plugin](../runtime/decode/pa_timing.py) tests a different, broader rule based on projection family and captured row count. It performs the retained kernel using the original model and runs a programmed wait on a parallel stream. Its digital control uses a different service table. Each timed comparison matches trace, identities, model, cache budget and token counts within a job. Seeds 8 and 9 use 24 calls per client. The selective simulator and broad timer answer different questions.

## Prefill and mixed batches

A request can have a long uncached prompt, a cached prefix or only one new token. On every batch containing prefill work, the [timing hook](../runtime/prefill/tp_plugin.py) applies its policy to the batch, including any decode rows scheduled alongside prefill. A pure decode batch runs native FP8. All modes use the same FP8 server and preserve the GPU KV cache.

The 2 × 2 × 3 grid spans Qwen3-8B and 32B, SWE and AgentX, and 1, 8 and 32 concurrent clients. SWE uses 16, 16 and 8 calls per client with seed 6. AgentX uses 16, 8 and 4 with seed 1. These are matched settings, each observed once per arm. SWE includes a second native run. The replay runs in closed loop, with preserved tool waits and staggered client starts. The input IDs preserve length and shared prefix structure. Each cell sends one warm-up request before measurement. The server request counter includes that request. The replay duration and output token counts exclude it.

| Arm | Work done by the GPU | What changes |
|---|---|---|
| `native` | Full server | Reference |
| `repeat` | Full server | SWE drift check |
| `all_proj` | Attention, cache and residual operations | External engine handles all four fused projection groups |
| `split` | Attention and calibrated projection shares | MLP divided by intermediate channels, one returned partial |
| `size` | Calibrated or zero projection shares | Calibration chooses by padded batch size |
| `heads` | Calibrated KV head groups and MLP channels | Each group keeps QKV, attention and its slice of O together |
| `heads_zero` | Zero prefill heads, calibrated MLP share | Repeats the selected head split in these five jobs |
| `tick` | Same head placement | Each external service wait is set to 1 ns. The hook, launches and joins remain. |

Calibration searches projection shares in 5% increments and all nine choices of GPU KV head count. The five jobs select zero GPU prefill heads and a 20% GPU MLP share. Moving from `split` to `heads` also changes the fraction and partition axis of the output projection. The comparison measures a placement change across the attention block. New prefill K and V are sent back to the GPU. Replicating pure-decode KV in the reverse direction for subsequent prompts and reserving the engine-side cache are implementation costs to check on a physical link.

The service example uses 90 banks of 48 × 48 cells, a nominal 15.3 GBd, a 22 TB/s private weight port, 450 GB/s in one direction, two bytes per activation and 2.5 μs synchronization per service call. Independent weight reads overlap compute. A serial link charge brackets the slower of the two. [The hook](../runtime/prefill/tp_plugin.py) charges the MLP at gate/up and joins at down. The GPU computes its leading channels. Timer-only outputs carry no numerical result. A [single-warp timer](../runtime/prefill/device_wait.py) reads the device clock, with the launch offset measured on the allocated GPU.

## Numerical comparisons

The [noise plugin](../runtime/pa_noise/__init__.py) runs on separate model requests. The main action test perturbs **all** prefill projection rows and the two attention products after the first position. It uses a 48-term noise model, input rotation, an exact first position, and digital treatment of large attention probabilities. It retains BF16 generation. In the action sensitivity, D2 also perturbs all decode projection rows. D1 adds decode attention. The 32B D1 sensitivity uses a replacement shard after a node fault. The original and repeat both miss the margin. The unmodified generation baseline for the differences uses FP8 prefill and BF16 decode.

[The parser](../runtime/swe_action_compare.py) normalizes JSON argument key order and compares each ordered list of names and arguments with BF16 on the same context. Two empty lists count as agreement. A matching action need not be correct. Each score uses 2,000 SWE contexts. Differences use 2,000 paired bootstrap draws over 449 sessions. A condition passes if its lower 95% endpoint is strictly above −3 percentage points. [The released code](../audit/quality.py) recomputes the differences and decisions from saved shares and interval endpoints. The original prompt text and generated replies are excluded.

The 204,736-position KL study uses a different decode program. It retains tokens present in both returned top-20 lists and pools the remaining probability. Its result depends on the vocabulary retained. The receiver check, full-readout IFEval and selective IFEval have separate denominators. In the full 32B test the verified replacement baseline is 454/541. The selective FP8 comparison remains 451 versus 450.

## Capacity and power

The [system model](../runtime/pa_engine.py) uses one-byte weights and a 19.2 TB/s store. The AgentX system grid uses 48 calls per client and a different seed from the GPU experiment. Its projected digital engine (S4) has 17.5 PFLOP/s peak FP8 and 70% utilization. S4p uses efficiencies derived from GPU calibration. Memory and link resources are matched. Area and power vary. The stronger digital reference bounds a design comparison and was never fabricated for this study.

A separate read-rate control floors each split projection time at the latency to read all the weights on one H200. Both workers still run. The constraint caps combined weight throughput without forcing a fixed 50:50 partition. Compare `TPm15` with `TPm15n` in [the control table](../data/systems/projection.csv).

The server power readings use cumulative NVML board energy divided by the actual output count. [The energy calculation](../audit/energy.py) adds the modeled engine energy for either its busy periods or the whole window. At 15.3 GBd, the 90 banks and eight logic dies draw 12.50 kW active and 7.47 kW idle in this model. Both estimates charge 6.5 pJ per bit read from the endpoint store. The counter includes weights and, under head placement, KV data. The powered case adds 40 W of memory standby power for the entire window. The recorded endpoint counters include one warm-up request per cell, while the board and output counts cover only the subsequent measurement. We cap charged busy time at window length. For the system simulation, the primary energy series incorporates measured H200 decode power. Time per output token, time to first token, end-to-end call latency, output rate over a whole trace and throughput under a latency target are different metrics. The final one requires separate SLO measurements.
