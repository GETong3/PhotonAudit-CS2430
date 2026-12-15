"""Keep measured GPU-board energy separate from modeled external power."""
from statistics import mean
from device import power_v4 as pv4
from .common import close, index, require, rows


def engine_joules(trace):
    """Clocked and continuously powered endpoints, using the recorded routing counters."""
    if trace["arm"] == "native":
        return 0.0, 0.0
    model, optics = pv4.pv3, pv4.n4
    banks, groups = 90, 12
    loss = optics.path_db(groups=groups, crossings=47,
                          mux=optics.MUX_DB[groups] + optics.EDGE_DB[groups])
    parts, static = pv4.bank("central", 15.3e9, n_rx=groups, R=optics.R_TFLN,
                             eta=optics.db(loss), slow=True)
    dies = model.n_logic(banks)
    active_w = banks * sum(parts.values()) + dies * model.val("p_die", "central")
    idle_bank = sum(watts if key in static else model.IDLE_FRAC * watts for key, watts in parts.items())
    idle_w = banks * idle_bank + dies * model.val("p_die_idle", "central")
    hbm_w = model.N_STACKS * model.val("p_hbm_idle_stack", "central")
    read_j = float(trace["engine_weight_GB"]) * 8e9 * model.val("e_hbm_bit", "central")
    duration = float(trace["duration_s"])
    busy = min(duration, float(trace["engine_service_ms"]) / 1000)
    require(0 <= busy <= duration and read_j >= 0, "Invalid endpoint timers")
    active_j = active_w * busy + read_j
    return active_j, active_j + idle_w * (duration - busy) + hbm_w * duration


def prefill_energy(energy, timing):
    ids = {"stockg": "native", "splitg@o15s@bal@mlpblock": "split", "headg@o15s@bal@mlpblock": "heads"}
    runs = index(timing, "job", "C", "arm")
    readings = index(energy, "job", "C", "mode_id")
    output = []
    for (job, c, mode), row in readings.items():
        trace = runs[job, c, ids[mode]]
        require(trace["model"] == row["model"] and trace["workload"] == row["wl"], "Wrong trace")
        gpu = float(trace["gpu_J"]) / int(trace["output_tokens"])
        close(gpu, row["gpu_J_per_tok"], 0.0001)
        native = float(readings[job, c, "stockg"]["gpu_J_per_tok"])
        busy, on = (gpu + joules / int(trace["output_tokens"]) for joules in engine_joules(trace))
        close(busy, row["sys_J_per_tok_busy"], 0.000051)
        close(on, row["sys_J_per_tok_on"], 0.000051)
        require(gpu - 0.0001 <= busy <= on, "Invalid energy components")
        output.append(dict(job=job, model=row["model"], workload=row["wl"], C=int(c), arm=ids[mode],
                           gpu_j=gpu, busy_j=busy, on_j=on, busy_ratio=busy/native, on_ratio=on/native))
    require(len(output) == 36, "Missing prefill power rows")
    return output


def tier_means(records):
    """Average across trace seeds first. The spread across tiers is a design sweep."""
    index(records, "variant", "C", "seed")
    tiers = []
    for variant in sorted({z["variant"] for z in records}):
        for clients in (1, 2, 4, 8, 16, 32):
            arm = [z for z in records if z["variant"] == variant and int(z["C"]) == clients]
            require({z["seed"] for z in arm} == {"1", "2", "42"}, "Unmatched trace seeds")
            design = arm[0]["design"]
            category = variant.split("_")[-1] if design == "optics" else "digital"
            tiers.append(dict(variant=variant, C=clients, family=category,
                              mean_ratio=mean(float(z["ratio"]) for z in arm)))
    return tiers


def study():
    kl = rows("decode/detectors")
    require(all(int(z["positions"]) == 43364 for z in kl), "Unpaired positions")
    arm = {z["run"].split("_", 1)[0]: float(z["kl"]) for z in kl}
    actions = index(rows("decode/actions_300"), "run", "metric")
    def count(name):
        return round(float(actions["q32_act_" + name, "same_action"]["share"]) * 300)
    return dict(prefill=prefill_energy(rows("prefill/power"), rows("prefill/jobs")),
                tiers=tier_means(rows("decode/clock_power")), kl_ratio=arm["2240855"]/arm["60995406"],
                digital_actions=count("pf8_dig_q16w7"), optical_actions=count("20_c1row_pf8"))


def report(result):
    print("32B AgentX | head-local schedule | joules per output token")
    print("  Clients    H200 board    With busy engine    With powered engine")
    for row in sorted(result["prefill"], key=lambda x: x["C"]):
        if row["model"] == "32B" and row["workload"] == "agentx" and row["arm"] == "heads":
            print(f"   {row['C']:>5}     {row['gpu_j']:9.3f}         {row['busy_j']:10.3f}            {row['on_j']:10.3f}")
    print("Board energy is measured. Engine power is modeled.")
    print("Separate decode design | SWE 32B, C=1 | modeled J/token relative to FP8")
    for name in ("fixed", "ideal", "digital"):
        tiers = [a["mean_ratio"] for a in result["tiers"] if a["family"] == name and a["C"] == 1]
        print(f"  {name:<8s} {min(tiers):.4f} to {max(tiers):.4f}   ({len(tiers)} tiers, 3 seeds each)")
    print(f"  Three detector pairs: KL / FP8 {result['kl_ratio']:.3f} across 43,364 positions")
    print(f"  Independent 300-context action test: optical {result['optical_actions']}, digital {result['digital_actions']} matches")
