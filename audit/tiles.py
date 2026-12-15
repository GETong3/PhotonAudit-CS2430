"""Compare tile arithmetic, single-call latency and whole-model perplexity separately."""
from collections import Counter
from math import expm1, sqrt
from statistics import median

from .common import close, index, require, rows


def pulses(records):
    """Per-trace correlation and sample-weighted error after a 128-period pilot."""
    require(len(index(records, "trace")) == 10, "Missing held-out trace")
    samples = sum(int(row["n_scope"]) for row in records)
    periods = sum(int(row["n_scored_pulses"]) for row in records)
    require((samples, periods) == (325170, 38370), "Incomplete scope window")

    def rmse(key):
        return 1000 * sqrt(sum(float(row[key]) for row in records) / samples)

    return dict(median_r=median(float(row["trace_r"]) for row in records),
                fitted_mv=rmse("sse_V2"), direct_mv=rmse("transfer_without_new_pilot_sse_V2"))


def residuals(records):
    """All candidates see the same 8 tokens x 16 full-K value-projection outputs."""
    index(records, "program", "trial")
    by_arm = {}
    for row in records:
        require(int(row["n"]) == 128, "Incorrect number of values")
        close(row["reference_ss"], records[0]["reference_ss"])
        diff = float(row["residual_ss"]) / float(row["reference_ss"])
        by_arm.setdefault(row["program"], []).append(diff)
    out = []
    for name, squares in by_arm.items():
        require(len(squares) == (5 if name.startswith("single") else 1), "Missing readout")
        out.append(dict(program=name, repeats=len(squares),
                        pooled_pct=100 * sqrt(sum(squares) / len(squares)),
                        worst_pct=100 * sqrt(max(squares))))
    return out


def prices(records):
    """Keep the measured graph credit and the original packing proxy for every option."""
    index(records, "model", "feed_TBps", "scenario")
    out = []
    for row in records:
        core = float(row["optical_core_sum_us"])
        read = float(row["weight_feed_sum_us"])
        fixed = float(row["preserved_fixed_pack_restore_control_proxy_us"])
        removed = float(row["measured_removed_graph_us"])
        native = float(row["measured_gpu_tpot_ms"])
        close(max(core, read), row["variable_service_us"])
        # The fixed term already includes synchronization and any shared-packing credit.
        cost = native + (max(core, read) + fixed - removed) / 1000
        close(cost, row["tpot_known_terms_with_digit_format_proxy_ms"])
        out.append(dict(model=row["model"], slots=int(row["slots_per_tile"]),
                        rate=int(row["physical_rate_GBd"]), feed=float(row["feed_TBps"]),
                        native_ms=native, subtotal_ms=cost, limit="core" if core > read else "weights"))
    return out


def study():
    llama = rows("decode/llama")
    tests = []
    for z in llama:
        delta = 100 * expm1(float(z["delta_nll"]))
        close(delta, z["delta_ppl_pct"])
        close(delta, 100 * (float(z["candidate_ppl"]) / float(z["bf16_ppl"]) - 1))
        if z["stage"] == "test":
            require(int(z["scored_tokens"]) == 450 * 128, "Incomplete held-out test")
            tests.append(dict(model=z["model"], route=z["arm_id"], calls=int(z["module_count"]),
                              delta_pct=delta, low=float(z["delta_ppl_ci_low"]), high=float(z["delta_ppl_ci_high"])))
    stress = Counter(z["status"] for z in llama if z["stage"] == "stress")
    require(sum(stress.values()) == 96 and len(tests) == 8, "Incomplete digit experiment")
    return dict(dots=residuals(rows("decode/residuals")), timing=prices(rows("decode/slots")),
                ppl=tests, stress=dict(stress), bench=pulses(rows("decode/pulses")))


def report(result):
    a = result["bench"]
    print(f"11.8 GHz optical receiver | 10 traces | median r {a['median_r']:.3f}")
    print(f"  RMS error before and after local pilot: {a['direct_mv']:.2f} -> {a['fitted_mv']:.2f} mV")
    print("Llama-8B V | 16 full rows, 8 development tokens | operator test")
    for a in result["dots"]:
        print(f"  {a['program']:<22} pooled {a['pooled_pct']:6.3f}%, worst {a['worst_pct']:6.3f}%")
    print("One bank | known time per decoded token | graph and format proxy, no split penalty")
    for a in result["timing"]:
        if a["model"] == "llama8b" and a["rate"] == 240:
            unit = "slot," if a["slots"] == 1 else "slots,"
            print(f"  {a['slots']:3d} {unit:6s} {a['feed']:5.3f} TB/s: {a['subtotal_ms']:6.3f} ms"
                  f" ({a['limit']}) vs {a['native_ms']:.3f} ms on RTX 5090")
    print("Protected digits only | 57,600 test positions per arm | relative perplexity change")
    for a in result["ppl"]:
        if a["route"].startswith("widest"):
            print(f"  {a['model']}  {a['calls']} calls  {a['route'][7:]:<13s} {a['delta_pct']:+.3f}%")
