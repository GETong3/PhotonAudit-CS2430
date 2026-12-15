"""Three decode experiments with different denominators."""
from collections import Counter
from math import fsum
from statistics import median

from .common import close, index, paired, require, rows


def screen(row, limit=2.0):
    """Gate one family at one layer. Layer 57 also checks later token positions."""
    errors = [float(row["quality_worst_three_pct"])]
    if row["extra_L57_worst_twelve_pct"]:
        errors.append(float(row["extra_L57_worst_twelve_pct"]))
    if row["scope"] == "calibration_layer":
        return "calibration"
    if max(errors) > limit:
        return "error"
    if row["phase0_W37_addresses_pass"] != "True":
        return "sram"
    native = float(row["native_H200_parity_stratum_us"])
    join = float(row["modeled_join_with_maximum_endpoint_us"])
    if join > 0.95 * native:
        return "time"
    return "route"


def compile_mask(records, program):
    by_key = index(records, "layer", "group")
    plan = index(program, "layer", "group")
    require(len(by_key) == 192 and len(plan) == 256, "Incomplete 64-layer screen")
    keep, reasons, saved = Counter(), Counter(), 0
    for key, item in by_key.items():
        reason = screen(item)
        reasons[reason] += 1
        selected = reason == "route"
        require(selected == (item["strict_transfer_proposal"] == "True"), f"Admission {key}")
        require(selected == bool(int(plan[key]["selected"])), f"Program mismatch {key}")
        if selected:
            keep[key[1]] += 1
    for key, item in plan.items():
        if key not in by_key:
            require(key[1] == "qkv_proj" and item["selected"] == "0", f"Unexpected {key}")
        delta = int(item["parity_native_ns"]) - int(item["charged_ns"])
        require(delta > 0 if item["selected"] == "1" else delta == 0, f"Bad charge {key}")
        saved += delta
    return dict(kept=dict(keep), reasons=dict(reasons), saved_us=saved / 1000)


def coverage(program):
    """Counts for the measured fixture and for a whole decoder differ by QKV."""
    fixture = index(rows("decode/rtx_mac"), "policy_calls", "group")
    chip = sum(int(r["optical_MAC_if_selected"]) for r in program if r["selected"] == "1")
    digital = sum(int(r["on_module_exact_digital_MAC"]) for r in program if r["selected"] == "1")
    out = []
    for a in rows("decode/coverage"):
        calls, label = a["program_calls"], a["linear_operators"]
        b = fixture[calls, "all_tested_projections"]
        total, optical, moved = int(a["macs"]), int(a["optical_macs"]), int(a["off_gpu_macs"])
        require(moved == int(b["routed_MAC_per_projected_step"]), "Inconsistent fixture")
        if calls == "144":
            require(chip == optical and moved == chip + digital, "Inconsistent MAC accounting")
        close(100 * optical / total, a["optical_pct"], 0.000006)
        close(100 * moved / total, a["off_gpu_pct"], 0.000006)
        out.append(dict(calls=int(calls), operators=label, macs=total, off_gpu=moved/total, optical=optical/total))
    return out


def compare_ports(mask):
    """Read full replay durations. Subtracting a fixed delta would miss batching changes."""
    full = index(rows("decode/closed"), "trace_sha256")
    matches = rows("decode/same_port")
    out = []
    for m in matches:
        if m["host_overlap"] != "conservative":
            continue
        a = full[m["trace_sha256"],]
        for field in ("workload", "C", "seed", "requests", "outputs", "M1_steps"):
            require(m[field] == a[field], f"Replay mismatch in {field}")
        native, opt, dig = (float(m[f"{k}_s"]) for k in ("native", "optical", "digital"))
        close(native, a["native_s"])
        close(opt, a["expanded_s"])
        close(mask["saved_us"], a["model_price_unpadded_M1_us_saved"])
        if int(m["C"]) == 1:
            close(native - mask["saved_us"] * 1e-6 * int(m["M1_steps"]), opt)
        recovered = (native / dig - 1) / (native / opt - 1) if native > opt else None
        out.append(dict(workload=m["workload"], C=int(m["C"]), seed=int(m["seed"]),
                        optical=native / opt, electronic=native / dig, recovered=recovered))
    require(len(out) == len(full), "Missing port control")
    return out


def server_pairs(records):
    """The H200 timer study uses a broad shape policy, independent of compile_mask."""
    fixed = ("model", "workload", "C", "K", "seed", "trace_hash", "identities_sha256",
             "requests", "tokens", "kv_bytes", "kv_tokens")
    out = []
    for stock, run in paired(records, ("job", "C"), "mode", "native_stock", fixed):
        for item in (stock, run):
            close(int(item["tokens"]) / float(item["seconds"]), item["tps"])
        out.append(dict(job=run["job"], model=run["model"], seed=int(run["seed"]),
                        C=int(run["C"]), mode=run["mode"], native_tps=float(stock["tps"]),
                        tps=float(run["tps"]), speed=float(stock["seconds"]) / float(run["seconds"])))
    return sorted(out, key=lambda v: (v["job"], v["C"], v["mode"]))


def blocks(records):
    index(records, "route_calls", "block", "mode")
    result = {}
    for mode in sorted({r["mode"] for r in records}):
        values = [float(r["milliseconds_per_graph"]) for r in records
                  if r["mode"] == mode and r["route_calls"] == "144"]
        require(len(values) == 11, f"Bad block count for {mode}")
        result[mode] = median(values)
    return result


def distribution(records):
    """Token-weighted KL on the intersection of the two top-20 sets plus one tail bin."""
    pairs = index(records, "workload", "idx", "arm")
    result = {}
    for arm in ("fp8", "noadc", "adc8"):
        group = [r for r in records if r["arm"] == arm]
        for row in group:
            ref = pairs[row["workload"], row["idx"], "fp8"]
            require(row["n"] == ref["n"], "Unmatched KL positions")
        total = sum(int(r["n"]) for r in group)
        require(total == 204736 and len(group) == 251, "Incomplete KL replay")
        result[arm] = 1000 * fsum(float(r["sum_kl"]) for r in group) / total
    return result


def position_check(cases, admission):
    """A later token exposed a failure at 5 GBd. Recompute both 4 GBd screens."""
    by_site = index(cases, "context", "answer_offset", "projection")
    contexts = Counter(key[0] for key in by_site)
    sites = {(c, t) for c, t, _ in by_site}
    require(len(contexts) == 3 and set(contexts.values()) == {8} and len(sites) == 12,
            "Need four positions per context and two projections per position")
    require(set(by_site) == {(c, t, p) for c, t in sites for p in ("gate_proj", "up_proj")},
            "Missing gate/up pair")
    for c, t in sites:
        gate, up = [by_site[c, t, p] for p in ("gate_proj", "up_proj")]
        require(gate["site"] == up["site"], "Inconsistent gate/up position")
    require(all(x["GBd"] == "4" and x["optical_rows"] == "128" for x in cases),
            "Different receiver or row count")
    initial = [x for x in cases if x["site"] == "initial"]
    require(Counter(x["context"] for x in initial) == {c: 2 for c in contexts},
            "Expected a single gate/up pair per initial context")
    require(all(float(x["reference_sq"]) > 0 and float(x["error_sq"]) >= 0 for x in cases),
            "Invalid squared error or reference")

    def worst(items):
        return 100 * max(float(x["error_sq"]) / float(x["reference_sq"]) for x in items)**0.5

    record = index(admission, "layer", "group")["57", "gate_up_proj"]
    close(worst(initial), record["quality_worst_three_pct"])
    close(worst(cases), record["extra_L57_worst_twelve_pct"])
    return worst(cases)


def answer_check(trials):
    """Each fixed-lane trial propagates 188 logical projection residuals at nine positions."""
    groups = index(trials, "item", "mode")
    modes = ("bf16", "native_repeat", "fixed_lane", "permuted_lane")
    require(set(groups) == {(str(i), mode) for i in range(1, 33) for mode in modes}, "Incomplete ARC panel")
    for row in trials:
        require(row["correct"] in ("0", "1") and row["answer_changed"] in ("0", "1")
                and 0 <= int(row["vocab_argmax_agree"]) <= 9, "Invalid ARC flag or count")
    values = []
    for i in range(1, 33):
        base = groups[str(i), "bf16"]
        trial = groups[str(i), "fixed_lane"]
        require(int(trial["registered_calls"]) == 188 * 9, "Missing residual injections")
        if trial["answer_changed"] == "0":
            require(trial["correct"] == base["correct"], "Inconsistent answer flags")
        values.append(trial)
    return dict(changed=sum(int(z["answer_changed"]) for z in values),
                correct=sum(int(z["correct"]) for z in values),
                token_matches=sum(int(z["vocab_argmax_agree"]) for z in values))


def study():
    program = rows("decode/candidate")
    mask = compile_mask(rows("decode/admission"), program)
    return dict(mask=mask, coverage=coverage(program), ports=compare_ports(mask), pairs=server_pairs(rows("decode/h200")),
                worst_4g=position_check(rows("decode/layer57"), rows("decode/admission")),
                arc=answer_check(rows("decode/arc")),
                rtx_ms=blocks(rows("decode/rtx_blocks")),
                mnats=distribution(rows("decode/distributions")))


def report(result):
    m = result["mask"]
    print("Selective schedule | Qwen3-32B | physical M=1")
    print("  Routed calls:", ", ".join(f"{v} {k}" for k, v in sorted(m["kept"].items())))
    print(f"  {sum(m['kept'].values())}/192 selected, {m['saved_us']:.3f} us modeled saving per eligible step")
    full = next(a for a in result["coverage"] if a["calls"] == 144 and "256" in a["operators"])
    print(f"  Of all block projections: {full['off_gpu']:.2%} of MACs off GPU, {full['optical']:.2%} optical")
    print("  Modeled SWE replay        Optical   Digital   Gain recovered")
    for row in result["ports"]:
        if row["workload"] == "swe" and row["C"] == 1:
            print(f"    C=1, seed {row['seed']}             {row['optical']:.3f}x    {row['electronic']:.3f}x       {row['recovered']:.1%}")
    print(f"  Layer 57 gate/up, 4 GBd, 12 positions: worst error {result['worst_4g']:.4f}%")
    print(f"  ARC residual replay: {result['arc']['changed']}/32 choices changed,"
          f" {result['arc']['correct']}/32 correct, {result['arc']['token_matches']}/288 top tokens retained")
    b = result["rtx_ms"]
    print(f"  RTX 5090, projections only: {b['serial_wait']:.3f} ms serial, {b['parallel_wait']:.3f} ms parallel")
    print(f"\nH200 vLLM | broad policy | {len(result['pairs'])} matched timer comparisons")
    for arm in result["pairs"]:
        if arm["job"] in ("64791144", "64791320") and arm["mode"] == "compiled_selective":
            print(f"  SWE, seed {arm['seed']}, C={arm['C']:2d}    {arm['native_tps']:7.2f} -> {arm['tps']:7.2f} output tok/s    {arm['speed']:.3f}x")
    d = result["mnats"]
    print(f"\nSeparate numerical replay | 204,736 positions | ADC8 {d['adc8']:.3f}, FP8 {d['fp8']:.3f} mnats")
