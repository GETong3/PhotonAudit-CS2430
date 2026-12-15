"""Two distinct policies: measured batch selection and a single-row numerical mask."""
from collections import defaultdict
from math import isfinite
from statistics import median

from audit.common import close, index, require, rows
from audit.decode import coverage

LAYERS = {"qkv_proj": 5, "o_proj": 6, "gate_up_proj": 4, "down_proj": 4}
CAPTURE_SIZES = {1, 2, 4, 8, 16, 24, 32}


def calibration(pairs):
    """Select on even layers alone. Report odd-layer medians without retuning."""
    cells = defaultdict(list)
    pair_ids = index(pairs, "group", "captured_M", "layer_bin", "block")
    for (group, m, split, block), row in pair_ids.items():
        ids = tuple(int(i) for i in row["layer_ids"].split("|"))
        require(group in LAYERS and split in ("odd", "even"), "Invalid projection or partition")
        start = int(split == "odd")
        require(ids == tuple(range(start, 2 * LAYERS[group], 2)), "Incorrect layer partition")
        native, join = float(row["native_fp8_us"]), float(row["parallel_direct_us"])
        require(all(isfinite(x) and x > 0 for x in (native, join)), "Invalid timing")
        duration = int(row["side_service_ns"])
        require(0 <= int(row["timer_offset_ns"]) < duration <= 1000 * join, "Invalid timing window")
        cells[group, int(m), split].append((int(block), native, join, ids, duration))
    require(len(cells) == 2 * 32 * len(LAYERS), "Incomplete calibration grid")
    audit = []
    for group in LAYERS:
        for m in range(1, 33):
            record = dict(group=group, M=m)
            for split in ("even", "odd"):
                batch = cells[group, m, split]
                require(sorted(x[0] for x in batch) == list(range(11)), "Expected eleven paired blocks")
                require(len({x[3:] for x in batch}) == 1, "Work or timer changed between blocks")
                ratios = sorted(t / n for _, n, t, _, _ in batch)
                # For 11 paired repeats the ninth smallest gives 96.73% one-sided coverage.
                record[split + "_native_us"] = median(x[1] for x in batch)
                record[split + "_join_us"] = median(x[2] for x in batch)
                record[split + "_ratio"] = ratios[5]
                record[split + "_upper"] = ratios[8]
                if split == "even":
                    record["selected"] = ratios[5] <= 1 / 1.05 and ratios[8] < 1
                    record["service_ns"] = batch[0][4]
                else:
                    require(batch[0][4] == record["service_ns"], "Holdout used a different timer")
            audit.append(record)
    return audit


def validate_policy(decisions, frozen, receipts):
    """A captured graph can cover just a subset of the calibrated physical batches."""
    policy = index(frozen, "group", "captured_M")
    by_key = {(r["group"], str(r["M"])): r for r in decisions}
    require(set(by_key) == set(policy), "Policy does not cover the calibration grid")
    for key, entry in by_key.items():
        require(str(int(entry["selected"])) == policy[key]["selected"], "Frozen selection changed")
    seen = index(receipts, "group", "captured_M")
    expected = {key for key, row in by_key.items() if row["selected"] and row["M"] in CAPTURE_SIZES}
    require(set(seen) == expected, "Graph receipts disagree with frozen policy and capture sizes")
    for key, receipt in seen.items():
        require(key in by_key and by_key[key]["selected"], "Unselected graph route")
        ns = int(receipt["absolute_service_ns"])
        require(ns == by_key[key]["service_ns"], "Changed service duration")
        delay = int(receipt["verified_programmed_ns"])
        require(0 < delay <= ns and ns - int(receipt["timer_node_offset_ns"]) == delay,
                "Invalid timer offset")
    return [dict(**row, captured=key in seen) for key, row in by_key.items()]


def gate_budget(m, store_tb_s=4.8):
    """20 GBd direct-store calibration. Units are bytes, TMAC/s and microseconds."""
    require(isinstance(m, int) and m > 0 and isfinite(store_tb_s) and store_tb_s > 0,
            "Positive row count and memory rate required")
    k, n = 5120, 2 * 17920  # 70% of each gate and up segment
    macs = k * n
    rate = 8 * 16**2 * 20 / 1000
    feed = 1.1875 * macs / (store_tb_s * 1e6)
    core = m * macs / (rate * 1e6)
    link = 2 * m * (k + n) / (0.5 * 1e6)
    return dict(M=m, feed_us=feed, core_us=core, link_us=link,
                side_us=2.5 + 1.0 + link + max(feed, core))


def gate_sweep(decisions):
    """Validate the timer inputs. The FP8 profile below is a proxy, unlike the paired timings."""
    targets = {d["M"]: d for d in decisions if d["group"] == "gate_up_proj"}
    service = [r for r in rows("decode/service") if r["group"] == "gate_up_proj"
               and r["model"] == "32B" and r["variant"] == "optics"]
    require(set(index(service, "tokens")) == {(str(i),) for i in range(1, 65)}, "Missing profile row")
    out = []
    for record in sorted(service, key=lambda r: int(r["tokens"])):
        m = int(record["tokens"])
        cost = gate_budget(m)
        for key in ("core", "feed", "side"):
            ref = record[("side_service" if key == "side" else key) + "_ns"]
            require(round(cost[key + "_us"] * 1000) == int(ref), "Timer arithmetic disagrees")
        cost["fp8_proxy_us"] = int(record["fp8_full_ns"]) / 1000
        cost["join_proxy_us"] = max(cost["side_us"], int(record["gpu_slice_ns"]) / 1000)
        close(cost["join_proxy_us"], int(record["joined_ns"]) / 1000, 0.00051)
        if m <= 32:
            require(targets[m]["service_ns"] == int(record["side_service_ns"]), "Calibration mismatch")
        out.append(cost)
    return out


def whole_trace(counts, closed, fraction):
    """Projection MACs on eligible steps divided by all projection MACs on the same trace."""
    key = ("workload", "C", "seed", "trace_sha256")
    counter, replay = (index(records, *key) for records in (counts, closed))
    require(set(counter) == set(replay) and len(counter) == 5, "Trace membership changed")
    output = []
    for k, row in counter.items():
        single, steps = int(row["single_steps"]), int(row["steps"])
        prompt, generated = int(row["prefill_rows"]), int(row["decode_rows"])
        ref = replay[k]
        require(0 <= single <= steps and single <= generated and prompt >= 0 and prompt + generated > 0 and
                (single, steps) == (int(ref["M1_steps"]), int(ref["all_steps"])), "Step mismatch")
        share = fraction * single / (prompt + generated)
        close(share, ref["all_phase_optical_MAC_fraction"])
        output.append(dict(workload=k[0], C=int(k[1]), seed=int(k[2]), prompt_rows=prompt,
                           decode_rows=generated, eligible_steps=single, steps=steps,
                           eligible_fraction=fraction, trace_fraction=share))
    return output


def study():
    raw = calibration(rows("decode/operator_pairs"))
    policy = validate_policy(raw, rows("decode/policy_32b"), rows("decode/captured"))
    full = next(r for r in coverage(rows("decode/candidate"))
                if r["calls"] == 144 and "256" in r["operators"])
    result = whole_trace(rows("decode/step_counts"), rows("decode/closed"), full["optical"])
    return dict(policy=policy, budget=gate_sweep(policy), coverage=result)


def report(study):
    print("H200 operator replay | 32B | separate 20 GBd timing study")
    print("  Calibrated routes:", sum(p["selected"] for p in study["policy"]),
          "  Captured pairs:", sum(p["captured"] for p in study["policy"]))
    print("  Gate/up, held-out layers       native     GPU + timer")
    for row in study["policy"]:
        if row["group"] == "gate_up_proj" and row["M"] in (1, 8, 13, 14, 15, 16, 17):
            print(f"  M = {row['M']:2d}                      {row['odd_native_us']:6.2f} us   "
                  f"{row['odd_join_us']:6.2f} us")
    print("Single-row schedule | 144 calls at 5/4 GBd | modeled replay")
    for cell in study["coverage"]:
        if cell["C"] == 1:
            print(f"  {cell['workload']:6s} seed {cell['seed']:2d}: "
                  f"{cell['eligible_steps']}/{cell['steps']} eligible steps, "
                  f"{cell['prompt_rows']:,} prompt + {cell['decode_rows']:,} decode rows, "
                  f"{cell['trace_fraction']:.3%} of all block projection MACs optical")
