"""Audit the H200 replay grid and recompute the endpoint cost of moving each tensor."""
from math import isfinite
from runtime.prefill import tp_service as service

from .common import close, index, paired, require, rows
from . import trace

DIMS = {"8B": (4096, 12288, 32, 36), "32B": (5120, 25600, 64, 64)}
ARMS = {"native", "all_proj", "size", "split", "heads_zero", "heads", "tick"}


def layer(model="32B", m=2048, baud=None, link=450.0, engine="o15s"):
    """All projection rows on the endpoint. This example excludes attention and GPU time."""
    if baud is None:
        baud = service.params(engine)["baud"] / 1e9
    require(isinstance(m, int) and m > 0 and all(isfinite(x) and x > 0 for x in (baud, link)), "Positive rows, baud and link required")
    h, width, heads, _ = DIMS[model]
    cfg = dict(hidden_size=h, intermediate_size=width, num_attention_heads=heads,
               num_key_value_heads=8, head_dim=128)
    p = service.params(engine, baud=baud * 1e9, link_bw=link * 1e9)
    entries = {}
    for group, (k, segments) in service.shapes(cfg).items():
        parts = service.parts_s(p, m, k, segments)
        close(parts["total"], service.call_parts(p, m, k, segments)[0])
        entries[group] = {key: value * 1e6 for key, value in parts.items()}
    total, core, weights = service.mlp_block_parts(p, m, h, width)
    entries["mlp_block"] = dict(link_in=m*h*2 / (link*1e3), core=core*1e6,
                                feed=weights/p["store_bw"]*1e6, link_out=m*h*2 / (link*1e3),
                                sync=p["sync"]*1e6, total=total*1e6)
    front = entries["qkv_proj"]["total"] + entries["o_proj"]["total"]
    separate = entries["gate_up_proj"]["total"] + entries["down_proj"]["total"]
    return dict(calls=entries, layer_rows=front + separate, layer_mlpblock=front + total*1e6)


def check_pricing():
    for row in rows("prefill/service"):
        a = layer(row["model"], engine=row["service"], baud=service.NAMED[row["service"]].get("baud", 15.3e9)/1e9)
        key = row["call"]
        if key in a["calls"]:
            for field, value in a["calls"][key].items():
                close(value, row[field], 0.051)
        else:
            close(a[key], row["total"], 0.051)


def validate_run(row):
    tokens = int(row["output_tokens"])
    duration, observed = float(row["duration_s"]), float(row["output_tps"])
    queue_ms = float(row["vllm_queue_ms_mean"])
    require(isfinite(queue_ms) and queue_ms >= 0, "Invalid queue duration")
    # Independent rounding of token rate to 0.001 and elapsed time to 0.01 s.
    require(tokens / (duration + 0.005) - 0.0005 <= observed <=
            tokens / (duration - 0.005) + 0.0005, "Throughput does not match the recorded duration")
    require(int(row["requests"]) == int(row["C"]) * int(row["K"]), "Incomplete requests")
    require(int(row["vllm_requests"]) == int(row["requests"]) + 1, "Unexpected server counter window")
    if row["arm"] not in ("native", "repeat"):
        require(row["over_maxm_calls"] == "0", "Unpriced fallback in a timed arm")
    if row["arm"] in ("heads", "heads_zero", "tick"):
        layers = DIMS[row["model"]][-1]
        # The block accounts for QKV, attention, O, gate/up and down at the hook.
        require(int(row["routed_calls"]) == int(row["prefill_steps"]) * layers * 5,
                "Head routing did not cover the expected calls")


def compare(records):
    """Hold job, prompts and output lengths fixed. Cached tokens can change with scheduling."""
    for row in records:
        validate_run(row)
    fixed = ("model", "workload", "C", "K", "seed", "kv_GiB", "requests",
             "output_tokens", "prompt_tokens", "cal_qkv", "cal_o", "cal_mlp", "cal_gpu_heads")
    cells = {}
    for stock, row in paired(records, ("job", "C"), "arm", "native", fixed):
        key = (row["model"], row["workload"], int(row["C"]))
        arms = cells.setdefault(key, {"native": stock})
        require(arms["native"]["job"] == row["job"], "Cross-job comparison")
        arms[row["arm"]] = row
    require(len(cells) == 12, "Incomplete 2 x 2 x 3 grid")
    results = []
    for (model, wl, clients), arms in sorted(cells.items(), key=lambda x: (int(x[0][0][:-1]), *x[0][1:])):
        require(arms.keys() == ARMS | ({"repeat"} if wl == "swe" else set()), "Incomplete controls")
        stock, split, head = (arms[name] for name in ("native", "split", "heads"))
        result = dict(job=head["job"], model=model, workload=wl, C=clients, requests=int(head["requests"]),
                      output_tokens=int(head["output_tokens"]), prompt_tokens=int(head["prompt_tokens"]))
        for arm in ("native", "all_proj", "split", "heads", "heads_zero", "size", "tick"):
            run = arms[arm]
            result[arm+"_tps"] = float(run["output_tps"])
            result[arm+"_ttft_s"] = float(run["ttft_mean_ms"]) / 1000
            result[arm+"_call_s"] = float(run["call_mean_s"])
            # The server aggregates one warm-up request in this counter.
            result[arm+"_queue_s"] = float(run["vllm_queue_ms_mean"]) / 1000
        result["speed"] = result["heads_tps"] / result["native_tps"]
        result["ttft_drop"] = 1 - result["heads_ttft_s"] / result["native_ttft_s"]
        result["vs_split"] = 1 - result["heads_ttft_s"] / result["split_ttft_s"]
        result["cached_delta"] = int(head["cached_tokens"]) - int(stock["cached_tokens"])
        results.append(result)
    return results


def study():
    check_pricing()
    restored, _ = trace.load()
    return dict(cells=compare(restored), model_us=layer())


def report(result):
    print("H200 vLLM | fixed token replay | timed endpoint | pure decode stays on GPU")
    print("Model   Trace    C    TTFT native -> heads (s)     Output tok/s      Ratio")
    for a in result["cells"]:
        print(f"{a['model']:>4}   {a['workload']:>6}  {a['C']:>2}  {a['native_ttft_s']:>9.3f} ->"
              f" {a['heads_ttft_s']:>8.3f}    {a['native_tps']:>7.2f} -> {a['heads_tps']:>7.2f}   {a['speed']:.3f}x")
    a = result["model_us"]
    print("\nModel only | 32B | 2,048 tokens | all projection rows offloaded")
    print(f"  MLP output traffic: gate/up {a['calls']['gate_up_proj']['link_out']:.2f} us,"
          f" one partial {a['calls']['mlp_block']['link_out']:.2f} us")
    print(f"  Projection time per layer: {a['layer_rows']:.2f} -> {a['layer_mlpblock']:.2f} us")
