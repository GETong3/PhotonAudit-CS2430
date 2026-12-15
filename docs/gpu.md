# Running a fresh GPU experiment

The short reproduction path uses [the recorded H200 outcomes](../data/prefill/jobs.csv). To measure new GPU work, run locally on a dedicated Linux allocation. The following is a compact launcher for SWE and AgentX. The submitted measurements come from the original scheduled runs with the same [plugin](../runtime/prefill/tp_plugin.py), [timer](../runtime/prefill/device_wait.py), [calibration](../runtime/prefill/tp_calibrate.py), [server](../runtime/prefill/tp_serve.py) and [collector](../runtime/prefill/tp_collect.py). The launcher has a print-only mode so the paths and commands can be checked on a laptop.

## Inspect the decode path

Start with `python -m decode --rows 1 15 17` on a CPU. It uses saved H200 pairs. The following source files show how those records were obtained.

1. [operator_profile.py](../runtime/decode/operator_profile.py) loads projection groups and times even and odd layer traversals. [layout_check.py](../runtime/decode/layout_check.py) checks the retained BF16 rows and their locations.
2. [routing.py](../decode/routing.py) reconstructs the 32B policy from the even layers. Compare [the frozen policy](../data/decode/policy_32b.csv) with [the captured graph sizes](../data/decode/captured.csv).
3. In [pa_timing.py](../runtime/decode/pa_timing.py), follow `_patch_dispatch`, `_execute` and `run_split`. The side stream waits for its input, runs [the calibrated delay](../runtime/decode/device_wait.py) and joins the current stream. Inspect [the two counter snapshots](../runtime/decode/window_snapshot.py) at idle boundaries.
4. [audit/decode.py](../audit/decode.py) pairs the recorded H200 arms by workload and job. [The service records](../data/decode/h200.csv) include the work needed to check the comparison.

These are the decode hooks and records used for the analysis. The fresh vLLM launcher below runs the separate prefill experiment. The last section runs a single feed-forward block on a local GPU.

## Prepare the machine

- One H200 with 141 GB HBM3e visible through NVML. The H200 calibration uses CUTLASS with FP8 weights and per-token activation scales. A different model of GPU changes the calibration and sometimes the kernel family.
- The vLLM 0.31.0 Linux environment used by the experiment includes Torch, Triton, FlashAttention, the vLLM CLI, Python and the NVIDIA Management Library bindings. Use a container with a single visible device and an otherwise idle board. The hooks depend on this vLLM version and the V2 model runner.
- Supply a local BF16 checkpoint for [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) or [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B). The server quantizes to FP8. It uses 2,048-token chunks, a fixed 48 GiB SWE cache, prefix caching and synchronous scheduling. Keep the model and cache bytes identical in every arm.
- Use a local SWE trace in the [LLMServingSim session format](https://github.com/casys-kaist/LLMServingSim/blob/main/docs/docs/workloads/overview.mdx). The study used `swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl`. Every nonempty line holds a session object with a `sub_requests` array. Each turn has `input_tok_ids` (integer array), `input_toks`, `output_toks` and optional `tool_duration_ns`. The first array encodes prefix identity. See [get_chains](../runtime/prefill/replay.py) for deterministic expansion and delays. A different trace is a new experiment.

## Rebuild the replay inputs

This optional CPU check starts from the [SWE sessions](https://github.com/casys-kaist/LLMServingSim/blob/d6f3a690a763fe5eaa01948f2b9bd72fa5db14e5/workloads/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl) and [AgentX block traces](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729). Use an empty directory for the downloads. The second file is 1.85 GB. Run these commands from the repository root.

```sh
mkdir -p build/inputs
curl -fL -o build/inputs/swe.jsonl \
  https://raw.githubusercontent.com/casys-kaist/llmservingsim/d6f3a690a763fe5eaa01948f2b9bd72fa5db14e5/workloads/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl
curl -fL -o build/inputs/traces.jsonl \
  https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/resolve/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl
python -m experiments.prepare --swe build/inputs/swe.jsonl \
  --agentx build/inputs/traces.jsonl --out build/inputs/agentx
```

For the smaller check, download only SWE and omit both `--agentx` and `--out`. [Preparation](../experiments/prepare.py) checks the source hashes, rebuilds the ordered token manifests and compares the prompt length, output budget and delay at each client turn with the [H200 events](../data/prefill/requests.csv). Expect 48 SWE windows with 6,400 requests and 42 AgentX windows with 2,912. For the examples below, replace `/traces` with the absolute path to `build/inputs`.

AgentX sessions serialize subagent calls in recorded start order. Each stream stops at its first context above 131,072 tokens. Seed 1 picks the starting session per client and a first turn in its middle half. Tool gaps are clipped to 0–300 seconds. Each client gets 48 turns, with block IDs salted by client and session. The scheduler takes the first 16, 8 or 4 turns at 1, 8 or 32 clients, respectively. The replay preserves prefix reuse and timing. The generated token IDs serve only as load, so the action test below uses separate prompts.

## Inspect or run

```sh
python experiments/prefill.py --checkpoint /models/Qwen3-32B --trace /traces/swe.jsonl --out runs/trial
```

To execute, replace the two input paths and add `--run`. Use a new output directory each time. The process checks the timer, measures kernel shares, then starts one loopback vLLM server at a time. The plan uses 16 calls from a single client. For the full SWE grid use `--grid 1:16:6,8:16:6,32:8:6`. Each triple gives client count, calls per client and trace seed. The calibration and services run on the same allocated device. The launcher rejects a device other than H200 or a calibration that fell back to BF16. It writes the calibrated GPU name to `gpu.csv` so the worker checks the FP8 kernel class at each intercepted projection.

- Inspect `timer.json` and `calib/`. A projection share minimizes the slower of GPU and external work. The head search starts at 0 GPU KV heads and considers all 8.
- `stock` omits the hook. `split` uses calibrated output rows and MLP channels. `head` keeps each head group together. `headtick` changes every external wait to 1 ns. The CPU path and joins still run.
- Check each mode for a successful validation, captured piecewise graphs, a native pure-decode graph, no unexpected fallbacks, measured power rows and paired input/output counts. Check `summary.tsv` and compare the trace manifests. GPU energy is the change in the cumulative board counter over the replay window.
- Retain preemption counts, cached tokens and run durations. Reordering requests or changing cache size can change both time to first token and output rate.

Use `--full` to add the size-dependent, full-projection and fixed-zero-head controls. The launcher compares hashes of tokenized inputs, waits and requested lengths across modes, then verifies request and token counts. It writes `paired.json` and permits collection only after those checks pass. On SWE the recorded study also repeated stock last.

To repeat the 32B, 32-client AgentX comparison, add a trace directory and keep the SWE file for warm-up.

```sh
python experiments/prefill.py --checkpoint /models/Qwen3-32B --trace /traces/swe.jsonl \
    --agentx-dir /traces/agentx --grid 32:4:1 --full --out runs/agentx32
```

Use `1:16:1,8:8:1` for the other 32B job and `1:16:1,8:8:1,32:4:1` for 8B. The example prints the plan until you append `--run`. AgentX uses `--agentx-dir` in [tp_serve.py](../runtime/prefill/tp_serve.py), 64 GiB of KV memory and a maximum length of 131,072 with YaRN. Its input files are named `agentx_c{clients}_k48_s{seed}.jsonl`, with one session per client. Each turn carries `block_ids`, `block_tokens`, length fields and the tool delay. [get_agentx_chains](../runtime/prefill/replay.py) expands a shared block ID to the same tokens within a cell. The replay also needs a SWE warm-up trace. Use the [AgentX workload documentation](https://docs.nvidia.com/aiperf/dev/tutorials/datasets-inputs/inference-x-agent-x-mvp-benchmark) when preparing new traces.

## Independent numerical study

Never score text returned by the timing plugin. In an eager vLLM process, add the absolute `runtime/` directory to `PYTHONPATH` and set `VLLM_PLUGINS=pa_noise`. Keep this process separate from the server above. Include `--enforce-eager --no-enable-prefix-caching --dtype bfloat16 --generation-config vllm` in the noise server command. Reusing cached prefixes can skip parts of the perturbation. The client needs `httpx`. [The plugin](../runtime/pa_noise/__init__.py) exposes the projection and attention precision choices. The main action setting uses these switches.

```sh
export PA_NOISE_MODEL=tile PA_NOISE_TILE=48 PA_NOISE_SIGMA_N=0.03605
export PA_NOISE_SCOPE=prefill PA_NOISE_POS=from:1 PA_NOISE_ROW_FRAC=1
export PA_NOISE_ATTN=1 PA_NOISE_QK_ROT=1 PA_NOISE_PROJ_ROT=1 PA_NOISE_PV_TAU=0.05
export PA_NOISE_SEED=1234 PA_NOISE_SELROWS=1 PA_NOISE_LOWMEM=1 PA_NOISE_ATTN_MEM_GB=2
```

The main run also uses a model-specific `PA_NOISE_ORDER` file. [make_order.py](../runtime/make_order.py) builds it from independent calibration tensors. Start with a local BF16 checkpoint and separate JSONL records containing `idx`, `instruction` and `output`. [capture_q3_ops.py](../runtime/capture_q3_ops.py) requires PyTorch and Transformers. It collects 32 calibration and 64 evaluation examples by default. Supply enough records with at least 48 answer tokens after truncation and check the counts printed during capture. Keep all calibration prompts out of the action test.

```sh
python runtime/capture_q3_ops.py --model /models/Qwen3-32B --answers /traces/chat32.jsonl --out cap32
python runtime/make_order.py cap32/ops 48 order_32b_t48.npz nodiag
export PA_NOISE_ORDER="$PWD/order_32b_t48.npz"
unset PA_NOISE_DIAG
```

For 8B, repeat capture with the matching model and answers, then run `python runtime/make_order.py cap8/ops 48 order_8b_t48.npz` and [`python runtime/make_best_diag.py cap8 diag8.npz`](../runtime/make_best_diag.py). Point `PA_NOISE_ORDER` and `PA_NOISE_DIAG` to those two absolute paths. Omitting the order file gives a natural-order ablation. D2 and D1 set the scope to `all` and set `PA_NOISE_ATTN_DECODE` to 0 and 1 respectively. Their projection coverage differs from the selective timing mask.

Use [swe_tf.py](../runtime/swe_tf.py) with `--gen` for greedy actions. For teacher forcing, add `--logits-processors pa_force:ForceTokens` to the server and supply `--score --targets reference.jsonl` to the client. [The force-token processor](../runtime/pa_force.py) keeps the continuation fixed. Use [swe_action_compare.py](../runtime/swe_action_compare.py) to resample sessions. Context records require an index, session ID, prompt IDs and length. The script expects `idx`, `session`, `prompt_ids` and `n_ctx`. Give the action parser the generated JSONL files with `text` fields. All runs, the reference and the context file must have the same unique indices. The companion `_tf.jsonl` files contain log probabilities and cannot be used as actions. Prompt text, token arrays, calibration captures and generated answers are kept outside the release. The study tables expose the pooled counts and paired uncertainty needed for [the acceptance test](../audit/quality.py).

For example, to compare generated tool calls against a BF16 reference and estimate the paired change from FP8, run the following on matching outputs. Here the labels name the local experiments.

```sh
python runtime/swe_action_compare.py --ref bf16.jsonl --ctx context.jsonl \
    --run pf8only=fp8.jsonl --run rtp170=optical.jsonl --floor pf8only --csv pair.csv
```

In the `same_action` row, `diff_lo` is the lower endpoint of the paired 95% interval in fractions. The run passes when this endpoint is strictly above −0.03. Resampling by session keeps dependent turns together.

## Check one MLP on a single GPU

The shorter path requires a CUDA device, PyTorch, Triton and safetensors. It needs three BF16 matrices (750 MiB) from a local [Qwen3-32B checkpoint](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137). The first shard and the index suffice for layer 0. The CUDA check ran on an RTX 5090 with PyTorch 2.11.0+cu128 and Triton 3.6.0.

```sh
python experiments/mlp_join.py
python experiments/mlp_join.py --checkpoint "$MODEL" --out build/join.json
```

The first command needs only Python. The second loads the weights and creates 96 seeded inputs. To test saved activations instead, pass `--captures "$INPUTS"` with NumPy installed. Both `L00_gate_proj.npz` and `L00_up_proj.npz` must hold identical raw BF16 words in a uint16 array named `h` whose last dimension is 5,120. The output path must be new. The original 96 captured inputs stay local. Seeded inputs give different errors.

[verify_sum](../experiments/mlp_join.py) computes the full BF16 MLP and splits its 25,600 channels 19 ways. Each test measures the norm of the difference divided by the norm of the full output. Keeping 20% of channels and omitting the other partial gives 80.208% error on the [saved run](../data/prefill/mlp_join.json). Restoring it gives 0.3423%. Both branches execute on this GPU. The experiment tests rounding and channel indexing.

The CUDA graph repeats the inputs to 2,048 rows. It computes the 80% partial in advance. The side stream waits for the modeled service time of this share while the GPU computes 20%. After the event, the graph adds the precomputed partial and checks every element against the same split without the wait. On each replay the main stream copies the timer witness after waiting on the join event. We verify the copy and all 10,485,760 BF16 output elements. The service targets are 299.81 and 253.21 microseconds at 450 and 900 GB/s. Those targets price 80% of the channels, whereas the paper's 350.84 microsecond example prices all channels. This check measures neither an optical waveform nor server throughput.
