# 1 · Decode from two weight stores

[Overview](../README.md) · [Inputs](../data/README.md#decode) · [Next: prefill](../prefill/README.md)

For one token, reading the weights takes longer than using them. The GPU and a second processor can each read a different part of a weight matrix. Both write directly to their assigned output rows. The next operation waits for both writers. The useful question is which calls can finish that way before the GPU would finish alone.

```sh
python -m decode --out build/decode
python -m decode --rows 1 11 15 17
```

Run from the repository root. The first command rebuilds the study in [execution order](study.py). The second inspects the gate/up projection. Change the projection with `--group o_proj`, `--group down_proj` or `--group qkv_proj`.

## From a pulse to a projection

| Step | What to check | Where |
| --- | --- | --- |
| Profile the GPU | Reconstruct arithmetic intensity and throughput for every recorded kernel. The roofline uses matrix dimensions for bytes and measured durations for time. | [Arithmetic](../audit/baseline.py) · [Roofline](../docs/roofline.svg) |
| Choose the readout | Hold out ten receiver traces. Sweep the clock, confirm the selected point at a fixed drive limit and compare two source powers on identical dot products. | [Device methods](../docs/device.md) · [Inputs](../data/README.md#gpu-and-optical-baselines) |
| Check what generalizes | The 124-slot program changes Llama-8B continuation perplexity by +0.357% with error-free digits. In the separate one-read test, lowering the clock and conditioning the inputs gets to 2.53% RMS error on 128 outputs. | [Matched rows and perplexity](../audit/tiles.py) · [Table 1](../docs/tables.md) |

One P256 bank needs an estimated 18.48 ms per Llama-8B token with protected digits. A single read drops the known subtotal to 12.19 ms at a 1.792 TB/s feed, close to the measured 12.24 ms on the 5090. We then move from replacing every projection to splitting selected rows across independent stores.

## Which calls pass the numerical screen?

![Qwen3-32B layer map and matched digital control for the selective policy](../docs/decode.svg)

[The selector](../audit/decode.py) screens 192 calls at a physical decode batch of one. It reserves the final layer, checks error and SRAM timing, then requires at least 5% lower modeled latency. **37 attention output, 44 gate/up and 63 down projections** pass. Each routes the last 70% of its rows to eight banks. The grouped receiver uses 5 GBd except for layer 57 gate/up at 4 GBd.

- **Per eligible step**, the external processor handles 47.88% of block projection MACs. Optical cells perform 46.72% and local digital logic handles the rest.
- **Over a request trace**, count all prompt and decode rows. For one AgentX client, 4,739 of 4,799 steps qualify, yet 115,328 prompt rows reduce optical coverage to **1.84%**. See [the denominator](routing.py) and `routing_coverage.csv`.
- **At equal memory bandwidth**, the 144-call simulation gives 1.154× on two single-client SWE traces. A 512-lane digital design recovers 97.2% of that gain on the same 4.8 TB/s port. A separate [5090 projection replay](../data/decode/rtx_blocks.csv) takes 18.92 ms with serial timing and 15.05 ms with overlap.

## Which batches run faster on the H200?

![H200 gate/up measurements, read and compute crossover, and calibrated split decisions](../docs/dispatch.svg)

This timing study uses a **separate 20 GBd direct-read model**. For gate/up, the engine needs 45.4 μs to fetch weights and 4.48 μs of arithmetic per token row. Both can run together. Arithmetic takes longer starting at 11 rows. The actual GPU kernel also changes speed with batch size.

1. [Calibrate](routing.py) on even layers. For each of 128 projection and batch pairs, the median of 11 split/native ratios must be at most 1/1.05. The ninth smallest ratio must be below one. Check the decision on odd layers without retuning.
2. [Inspect the captures](../data/decode/captured.csv). Of 58 selected pairs, 15 occur at captured sizes. At 17 rows the split wins on held-out gate/up timings, but a graph with that physical size is absent. See `routing_policy.csv` for both flags.
3. [Run the timing hook](../runtime/decode/pa_timing.py). The H200 runs its own rows and waits for a second stream before using the output. At one row the held-out median drops from 67.74 to 50.14 μs. At 15 rows the split takes 74.22 μs against 70.03 μs on the GPU alone.
4. [Compare matched service runs](../data/decode/h200.csv). With 24 SWE calls per client, single-client output rates rise from 74.87 to 87.83 and from 63.89 to 74.17 tokens/s. At 32 clients the changes are −1.5% and +1.1%.

The server measures the schedule with a timed external branch. The numerical screen, simulated traces and server runs have separate records. [Measurement details](../docs/measurement.md#decode) · [GPU source walk](../docs/gpu.md#inspect-the-decode-path)

**Next** · A prompt reuses the same weights. [How much faster must the external array be for prefill?](../prefill/README.md)
