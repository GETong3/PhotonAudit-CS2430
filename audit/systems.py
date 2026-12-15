"""Read the trace simulator controls with their fixed priorities and power convention."""
from .common import index, require, rows

# Later runs supersede duplicates. The two CPU-penalty sweeps are sensitivities.
PRIORITY = {
    "base": ("m2s3", "m2s2", "m2s1y", "m2s1x", "m2s3cpu0"),
    "hc": ("m2s2h", "m2s1zh", "m2s1yh"),
    "hcm2048": ("m2s3h",),
}
KEY = ("sys", "model", "wl", "C", "variant")


def select(records):
    index(records, *KEY, "tag")
    chosen = {}
    for row in records:
        require(row["source"] == "sim" and row["status"] == "done", "Wrong study or incomplete run")
        order = PRIORITY[row["variant"]]
        if row["tag"] not in order:
            continue
        key = tuple(row[field] for field in KEY)
        if key not in chosen or order.index(row["tag"]) < order.index(chosen[key]["tag"]):
            chosen[key] = row
    return chosen


def study():
    grid = select(rows("systems/scenarios"))
    out = []
    for key, row in grid.items():
        system, model, workload, clients, variant = key
        out.append(dict(system=system, model=model, workload=workload, C=int(clients),
                        variant=variant, tag=row["tag"], tps=float(row["whole_run_tok_s"]),
                        ttft_s=float(row["run_mean_ttft_s"]), tpot_ms=float(row["run_mean_tpot_ms"]),
                        call_s=float(row["run_mean_call_latency_s"]),
                        j=float(row["J_per_tok_h200_dec_meas"]),
                        j_high_digital=float(row["J_per_tok_s4_plus_dm"]),
                        j_low_optical=float(row["J_per_tok_logic_scaled_dm"])))
    return dict(grid=out)


def report(result):
    print("Projected systems | Qwen3-32B AgentX | 48 calls per client | 19.2 TB/s endpoint")
    print("  S1 GPU, S3c153 optical prefill, S4 and S4p electronic prefill")
    print("  C    Design    TTFT (s)    Output tok/s    System J/output token")
    main = {a["system"]: {} for a in result["grid"] if a["system"] in {"S1", "S3c153", "S4", "S4p"}}
    for a in result["grid"]:
        if (a["system"] in main and a["model"] == "32b" and
                a["workload"] == "agentx" and a["variant"] == "base"):
            main[a["system"]][a["C"]] = a
    for c in (1, 32):
        for system in ("S1", "S3c153", "S4", "S4p"):
            entry = main[system][c]
            print(f" {c:>2}    {system:>6}   {entry['ttft_s']:>8.3f}    {entry['tps']:>11.3f}    {entry['j']:>12.3f}")
