# Evidence index

All files are UTF-8 CSV or JSON. Missing measurements are empty. Durations are in the units carried by the column names. A MAC is one multiply-accumulate, counted as two floating-point operations. C counts clients and K counts calls per client in workload records. In kernel shapes, M counts token rows, K is the input dimension and N the output dimension.

## GPU and optical baselines

| Records | Use |
| --- | --- |
| [Graph runs](baseline/graph_runs.csv) and [kernel timings](baseline/graph_kernels.csv) | Join on `run`. Eleven completed Llama profiles on the RTX 5090 yield 1,803 observations per phase. Keep the final vocabulary projection separate from the 1,792 block projections. The Llama-8B batch-32, context-2,048 workload exceeded memory and contributes no data. |
| [Clock sweep](baseline/analog_sweep.csv) and [confirmation](baseline/analog_selected.csv) | Development uses the worse of two seeds. The independent ±0.50 V check uses five seeds. The saved fraction counts MACs avoided after digital correction against the entire Llama-8B first value projection. |
| [Dot products](baseline/power.csv) | Each row pairs one ideal 16-term dot with both 80 GBd simulations. The 4,096 rows share inputs and seed across source powers. |
| [Digit sweep](baseline/digits.csv) | P256 response, clock, minimum normalized half-eye, incorrect decisions, photodetector current-limit hits, peak current, peak drive and number of decisions. The field `flat` identifies the equalized response. |

## Decode

| Files under [decode](decode/) | Unit of observation and provenance |
|---|---|
| [operator_pairs.csv](decode/operator_pairs.csv) | H200 job 64754825. Four projection families × 32 physical row counts × two layer partitions × 11 paired timing blocks. Compare a native FP8 call with a GPU slice and concurrent timer. |
| [captured.csv](decode/captured.csv) | Job 64791072. The 15 captured pairs include both the absolute delay and the programmed duration after offset correction. These are the 15 of 58 calibrated pairs present at captured sizes. |
| [step_counts.csv](decode/step_counts.csv) | Join the five simulator traces to [closed.csv](decode/closed.csv) by workload, concurrency, seed and trace digest. Each prompt and decode row contributes to the denominator for optical MAC coverage. |
| [pulses.csv](decode/pulses.csv) | Ten held-out optical receiver acquisitions. The first 128 periods fit timing, baseline and gain on each trace. Squared errors cover the remaining 325,170 recorded samples at 100 GSa/s. No private waveforms are required. |
| [llama.csv](decode/llama.csv), [slots.csv](decode/slots.csv), [residuals.csv](decode/residuals.csv) | Llama 1B and 8B, 110 quality records including 96 bit-error stress settings, and 16 one-bank timing counterfactuals for the widest placement. The residual file gives sums of squares on 128 matched outputs per trial, with a GPU and a protected-digit reference. The original graph cost, packing and synchronization are preserved. The 8B down-packing and graph split costs remain unpriced. |
| [layer57.csv](decode/layer57.csv) | Three original positions plus nine more in the same three contexts. At 4 GBd each position has separate gate and up predictions, 128 outputs per matrix. |
| [arc.csv](decode/arc.csv) | Paired Qwen3-32B [ARC](https://arxiv.org/abs/1803.05457) replay with no prompt text. At each of nine forced positions per question, fixed-lane replay injects archived error patterns for 188 logical matrices in 144 fused calls. Token agreement and agreement on the final choice are separate metrics. |
| [admission.csv](decode/admission.csv), [candidate.csv](decode/candidate.csv), [coverage.csv](decode/coverage.csv) | One layer × family per row in the 192-candidate sample and 256-entry program. All QKV calls stay native. Three denominators expose the effect of adding QKV and the vocabulary head to the accounting. |
| [closed.csv](decode/closed.csv), [same_port.csv](decode/same_port.csv), [memory.csv](decode/memory.csv) | Full trace simulations and the paired digital control keyed by trace SHA-256, followed by a power and store sensitivity. The last table uses a different host and replay convention. |
| [rtx_blocks.csv](decode/rtx_blocks.csv), [rtx_mac.csv](decode/rtx_mac.csv) | RTX 5090 projection graph blocks with run IDs, plus arithmetic coverage of the 192-call fixture. |
| [service.csv](decode/service.csv), [8B policy](decode/policy_8b.csv), [32B policy](decode/policy_32b.csv), [h200.csv](decode/h200.csv) | Broader shape policy, input to the decode hook and seven H200 run summaries. The service table includes digital and rate-matched diagnostic controls. `native_stock` is the reference. Pair within each job and C. |
| [distributions.csv](decode/distributions.csv) | Three precision conditions × 251 matched sequences. Retain per-sequence sums for the optional paired bootstrap. |
| [actions_300.csv](decode/actions_300.csv), [detectors.csv](decode/detectors.csv), [clock_power.csv](decode/clock_power.csv) | Independent 300-context, 50-session action control, 43,364 forced positions in the three-pair receiver study and 360 energy records. For optical variants x and a count 64 and 96 amplifier channels. Suffixes 024, 05 and 1 cost 0.24, 0.5 and 1 pJ per sample. |

## Prefill

[MLP calibration](prefill/mlp_calibration.csv) records five prompt sizes at 21 retained GPU shares plus the full FP8 baseline for each size. The H200 completed the calibration in job 358551 before the subsequent serving workload was interrupted. The 110 timings are used only for the block comparison. All request results below come from separate completed windows.

[Client events](prefill/requests.csv) are keyed by run, client and ordinal. A new session can reset its turn counter. Each row stores input, output and cached token counts, the tool delay in microseconds, and relative submission, first token and completion times in nanoseconds. [Window records](prefill/windows.csv) link the run to a job, trace digest, policy, full elapsed time and two cumulative queue snapshots. Clock units are storage units. The timer resolution need not be a nanosecond. [Power samples](prefill/h200_power.csv) group the 70,703 NVML readings in four 32B AgentX windows by second. Each bin carries a sample count, mean power, mean GPU utilization and cumulative energy relative to the first in-window reading. No power from the external engine enters this file.

[One real BF16 MLP](prefill/mlp_join.json) contains 19 numerical splits on the RTX 5090 and two CUDA stream checks. The model and inputs differ from the full H200 server. See the [procedure](../docs/gpu.md#check-one-mlp-on-a-single-gpu).

[Five completed H200 jobs](prefill/jobs.csv) provide 90 rows. Each row names one server mode for one client count. The table retains the original counter window, job ID, service times, power integral, model, workload and calibration shares. Column `cal_gpu_heads` records the calibrated number, including on rows where this parameter is unused. The time-to-first-token measurements are client observations in milliseconds. Jobs 1879183 and 1879184 cover 32B and 8B SWE. Jobs 1879185 and 1879186 split 32B AgentX across client counts. Job 1879187 covers 8B AgentX.

[Service prices](prefill/service.csv) give the original 2,048-row, zero-GPU-share breakdown for the nominal and fast optical models and a digital reference. [Power](prefill/power.csv) pairs measured board joules per output token with two ways of charging the engine. See [the protocol](../docs/measurement.md).

## Quality

- [8B](quality/actions_8b.csv) and [32B](quality/actions_32b.csv) give greedy generation on 2,000 SWE contexts. `pf8only` is FP8 prefill with BF16 decode. `rtp170` identifies a fixed noise model with rotations and attention protection. The tag does not specify an achieved hardware rate. `d2` and `d1` expand the noisy scope into generation. `fp8all` applies FP8 in both phases.
- [Shard sensitivity](quality/shard_check.csv) preserves the first 32B D1 result and a repeat of the suspect shard. [Reduced noise](quality/reduced_noise.csv) is an independent 8B H200 study. [Tool calls](quality/tool_calls.csv) gives the 135 task-group contrasts with Holm-adjusted p-values. The latter refer to BFCL correctness, a different measure from SWE agreement.
- [IFEval](quality/ifeval.csv) preserves summary-level paired contrasts and the verified 32B replacement control. [Prompt tasks](quality/prompt_tasks.csv) holds separate math and instruction trials. Missing GSM8K values mark IFEval-only repetitions.
- [Ranges](quality/ranges.csv) gives activation tail statistics. [Teacher-forced scores](quality/teacher.csv) and [long context](quality/long_context.csv) give short chat, WikiText, long PG-19 windows and retrieval tests. A run tag and hardware field keep the A100 FP8 reference distinct from H200.

## System controls

- [GPU layers](systems/gpu_layers.csv) and [intensity](systems/intensity.csv) give six reference conditions. FP8 projection cost rescales measured H200 BF16 kernels using a precision microbenchmark. Attention and elementwise profiles are measured. Online conversion is covered separately by the server.
- [Fc153](systems/Fc153.json), [FDc153C](systems/FDc153C.json), [DIG](systems/DIG.json) and [DIGDP](systems/DIGDP.json) specify optical and electronic engines, for prompt processing and the decode extensions.
- [Projection](systems/projection.csv) holds per-layer projection-plus-SiLU times. [Fixed split](systems/fixed_split.csv) compares full trace outcomes for these placements. [Validation](systems/validation.csv) compares the simulator with native H200 runs at matched lengths. Read `rm` and `orig` as separate variants where present.
- [System scenarios](systems/scenarios.csv) preserves 919 recorded settings including repeats and sensitivity runs. [Selection](../audit/systems.py) applies a fixed tag priority before reporting. The main energy field is `J_per_tok_h200_dec_meas`. S1 is one GPU, S3c153 uses optical prefill and S4 uses digital prefill. The suffix p in S4p selects the calibrated utilization sensitivity.

The export keeps aggregate numerical records and experiment identifiers. It omits prompts, responses, job logs and machine paths. The [manifest](../checksums.sha256) binds the tables and the research implementations. Source comments and import paths have been adapted for this release.
