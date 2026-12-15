"""Service time of the external engine for one projection call (PhotonAudit timed partial prefill, 12-09).

The engine computes the rows of one projection call that the GPU does not keep. For a call with M token rows,
input width K and n_opt engine rows (summed over the fused segments, each segment tiled separately):

  link_in  = in_bytes * M * K / link_bw        activations from the GPU (one copy per call; fused q/k/v and gate/up
                                               share their input)
  core     = optics : ceil(tiles / banks) * (M / baud + t_sw),  tiles = sum_seg ceil(K/n) * ceil(rows_seg/n)
             digital: 2 * M * K * n_opt / (peak_flops * efficiency)
  feed     = w_bytes * K * n_opt / store_bw     weights from the engine's own memory; overlaps the core
  link_out = out_bytes * M * n_opt / link_bw    results back to the GPU
  sync     = control synchronization per call (includes the link latency)

Two ways to combine them:
  serial (main, conservative; the team's convention for the decode sidecar):
      sync + link_in + max(core, feed) + link_out
  pipe (optimistic bound: input, compute and output fully overlapped):
      sync + max(link_in, max(core, feed), link_out)
Timer scales: a name "<service>x<k>" (e.g. o15sx0.25) is that service with every call's time (and core time)
multiplied by k. These runs read the measured end-to-end time as a curve of engine time, so other links or clocks
can be mapped onto it without new runs.

The optical core follows the v3 engine model (runtime/pa_engine.py):
90 banks of 48x48 tiles, t_sw 0.07 ns, HBM4 22 TB/s. The link is NVLink 4 one way, 450 GB/s (the H200's side),
as in the serving simulator (notes/serving_sim_2026-12-05.md section 3). Digital engines use the same link, sync
and store. Writing a service file:  python3 tp_service.py write <name> [key=value ...] > <name>.json

12-12 (plugins/pa_timed_prefill_g2): head_qkv_parts, attn_parts and head_o_parts time the attention block split by
KV heads (modes head and headtick); everything above is unchanged, so service files and the times of the earlier
modes are the same as in plugins/pa_timed_prefill_g.
"""
import hashlib
import json
import math
import sys

DEFAULTS = dict(kind="optics", banks=90, tile=48, baud=15.3e9, t_sw=0.07e-9, store_bw=22e12, w_bytes=1.0,
                link_bw=450e9, in_bytes=2.0, out_bytes=2.0, sync=2.5e-6, compose="serial",
                peak_flops=0.0, efficiency=1.0, scale=1.0)

# Named services used by the runs (clocks from audit/device.py).
NAMED = {
    "o15s": dict(baud=15.3e9),                       # row-end detectors, per-class r (average): 12-08 main
    "o15p": dict(baud=15.3e9, compose="pipe"),
    "o40s": dict(baud=39.6e9),                       # detectors inside the array, per-class r (average)
    "o40p": dict(baud=39.6e9, compose="pipe"),
    "o170s": dict(baud=170e9),                       # 12-05 design point (tier B, needs an equalizer)
    "o170p": dict(baud=170e9, compose="pipe"),
    # Strong digital engine S4 (Rubin-class matrix unit, 17.5 PFLOPS FP8 at 70 %), same link, store and sync.
    "s4s": dict(kind="digital", peak_flops=17.5e15, efficiency=0.7),
    "s4p": dict(kind="digital", peak_flops=17.5e15, efficiency=0.7, compose="pipe"),
    # Mid and low ASIC tiers with own peak and memory bandwidth, 70 % of the
    # peak as for S4; same link and sync as the optical engine, so only the engine itself differs.
    "g3s": dict(kind="digital", peak_flops=1678e12, efficiency=0.7, store_bw=3.7e12),   # Intel Gaudi 3 PCIe card
    "q1s": dict(kind="digital", peak_flops=870e12, efficiency=0.7, store_bw=548e9),     # Qualcomm Cloud AI 100 Ultra
}


def params(name, **over):
    p = dict(DEFAULTS)
    if name not in NAMED and "x" in name:              # timer scale: <service>x<k>
        base, k = name.rsplit("x", 1)
        p.update(NAMED[base])
        p["scale"] = float(k)
    else:
        p.update(NAMED.get(name, {}))
    p.update(over)
    p["name"] = name
    return p


def _compose(p, link_in, core, feed, link_out):
    work = max(core, feed)
    if p["compose"] == "pipe":
        t = p["sync"] + max(link_in, work, link_out)
    else:
        t = p["sync"] + link_in + work + link_out
    return t * p.get("scale", 1.0)


def call_parts(p, m, k, rows):
    """One projection call: m token rows, input width k, `rows` = list of engine rows per fused segment.
    Returns (total s, core s, weight bytes read from the engine's store)."""
    n_opt = sum(rows)
    if n_opt <= 0:
        return 0.0, 0.0, 0.0
    link_in = p["in_bytes"] * m * k / p["link_bw"]
    link_out = p["out_bytes"] * m * n_opt / p["link_bw"]
    wbytes = p["w_bytes"] * k * n_opt
    if p["kind"] == "optics":
        n = p["tile"]
        tiles = sum(math.ceil(k / n) * math.ceil(r / n) for r in rows if r > 0)
        core = math.ceil(tiles / p["banks"]) * (m / p["baud"] + p["t_sw"])
    else:
        core = 2.0 * m * k * n_opt / (p["peak_flops"] * p["efficiency"])
    return _compose(p, link_in, core, wbytes / p["store_bw"], link_out), core * p.get("scale", 1.0), wbytes


def service_s(p, m, k, rows):
    """Seconds for one call: m token rows, input width k, `rows` = list of engine rows per fused segment."""
    return call_parts(p, m, k, rows)[0]


def mlp_block_parts(p, m, h, i_eng):
    """The engine's share of one MLP block split by intermediate channels ("mlpblock" layout): the engine receives
    x (m x h) once, computes gate and up for its i_eng channels, SiLU*up on its logic dies, and its K-slice of down,
    and returns one partial sum (m x h) that the GPU adds to its own. Returns (total s, core s, weight bytes)."""
    if i_eng <= 0:
        return 0.0, 0.0, 0.0
    link_in = p["in_bytes"] * m * h / p["link_bw"]
    link_out = p["out_bytes"] * m * h / p["link_bw"]
    wbytes = p["w_bytes"] * 3 * h * i_eng
    if p["kind"] == "optics":
        n = p["tile"]
        t_gu = math.ceil(2 * math.ceil(h / n) * math.ceil(i_eng / n) / p["banks"]) * (m / p["baud"] + p["t_sw"])
        t_dn = math.ceil(math.ceil(i_eng / n) * math.ceil(h / n) / p["banks"]) * (m / p["baud"] + p["t_sw"])
        core = t_gu + t_dn
    else:
        core = 2.0 * m * 3 * h * i_eng / (p["peak_flops"] * p["efficiency"])
    return _compose(p, link_in, core, wbytes / p["store_bw"], link_out), core * p.get("scale", 1.0), wbytes


def mlp_block_s(p, m, h, i_eng):
    return mlp_block_parts(p, m, h, i_eng)[0]


# ---- 12-12: attention block split by KV heads (tp_plugin.py modes head and headtick) ----------------------------------
# The engine takes kv_e of the kvh KV heads (and the g query heads of each). Three calls per layer, each joined by the
# GPU as before (serial composition per call):
#   qkv  the engine's q, k and v rows (head_qkv_parts): x comes over the link; only the new K and V of its heads go
#        back (the GPU keeps every head's KV for decode); its Q stays on the engine.
#   attn the engine's attention for its heads in this step (attn_parts): Q, K and V of its heads are already on the
#        engine and the output stays there, so there is no link term.
#   o    the engine's K-slice of o_proj over its heads (head_o_parts): one partial sum (m x h) goes back, the GPU adds it.
# Attention on the optical core follows LLMServingSim serving/core/pa_engine.py (12-08 dataflow, "t_attn"): per
# request r with q_r new tokens and k_r earlier tokens, keff_r = k_r + q_r / 2 and
#   t_opt = sum_r ceil(kv_e * 2 * ceil(hd / tile) * ceil(keff_r / tile) / banks) * (g * q_r / baud + t_sw).
# The logic dies compute the exponentials (exp_rate), the q/k norm and RoPE of the engine's heads (ew_rate), and the
# attention part of the exact fixes of the simulator's main engine (fixes r and t of PAENGFc153, fix_ops_per_elem
# operations per element); the store reads the K and V of the engine's heads (kv_bytes per element).
ATTN = dict(exp_rate=8.56e13, ew_rate=1.28e14, kv_bytes=2.0, fixes="rt", pv_digital_keys=2.6, fix_ops_per_elem=5.0)


def head_qkv_parts(p, m, h, kv_e, g, hd):
    """qkv_proj rows of the engine's kv_e KV heads: q rows kv_e*g*hd, k and v rows kv_e*hd each.
    Returns (total s, core s, weight bytes)."""
    if kv_e <= 0:
        return 0.0, 0.0, 0.0
    rows = [kv_e * g * hd, kv_e * hd, kv_e * hd]
    n_opt = sum(rows)
    link_in = p["in_bytes"] * m * h / p["link_bw"]
    link_out = p["out_bytes"] * m * 2 * kv_e * hd / p["link_bw"]
    wbytes = p["w_bytes"] * h * n_opt
    if p["kind"] == "optics":
        n = p["tile"]
        tiles = sum(math.ceil(h / n) * math.ceil(r / n) for r in rows)
        core = math.ceil(tiles / p["banks"]) * (m / p["baud"] + p["t_sw"])
    else:
        core = 2.0 * m * h * n_opt / (p["peak_flops"] * p["efficiency"])
    return _compose(p, link_in, core, wbytes / p["store_bw"], link_out), core * p.get("scale", 1.0), wbytes


def head_o_parts(p, m, h, kv_e, g, hd):
    """o_proj K-slice over the engine's heads (input width kv_e*g*hd, output h): no input transfer, one partial sum
    back. Returns (total s, core s, weight bytes)."""
    if kv_e <= 0:
        return 0.0, 0.0, 0.0
    kk = kv_e * g * hd
    link_out = p["out_bytes"] * m * h / p["link_bw"]
    wbytes = p["w_bytes"] * kk * h
    if p["kind"] == "optics":
        n = p["tile"]
        core = math.ceil(math.ceil(kk / n) * math.ceil(h / n) / p["banks"]) * (m / p["baud"] + p["t_sw"])
    else:
        core = 2.0 * m * kk * h / (p["peak_flops"] * p["efficiency"])
    return _compose(p, 0.0, core, wbytes / p["store_bw"], link_out), core * p.get("scale", 1.0), wbytes


def attn_parts(p, reqs, kv_e, g, hd, a=None):
    """The engine's attention for its kv_e KV heads in one step; reqs = [(q_r, k_r), ...] for every request of the
    batch (q_r tokens in this step, k_r tokens before it; decode tokens of a mixed batch are requests with q_r = 1).
    Returns (total s, core s, KV bytes read from the engine's store)."""
    a = ATTN if a is None else a
    if kv_e <= 0:
        return 0.0, 0.0, 0.0
    qh = kv_e * g
    n = p["tile"]
    t_opt = exps = scores = kvb = 0.0
    tokens = 0
    for q, k in reqs:
        if q <= 0:
            continue
        ke = k + q / 2.0
        tokens += q
        if p["kind"] == "optics":
            t_opt += math.ceil(kv_e * 2 * math.ceil(hd / n) * math.ceil(ke / n) / p["banks"]) * (g * q / p["baud"]
                                                                                              + p["t_sw"])
        else:
            t_opt += 4.0 * qh * q * ke * hd / (p["peak_flops"] * p["efficiency"])
        exps += qh * q * ke
        scores += qh * q * ke
        kvb += a["kv_bytes"] * (k + q) * 2 * kv_e * hd
    if tokens == 0:
        return 0.0, 0.0, 0.0
    logic = tokens * 2 * (qh + kv_e) * hd / a["ew_rate"] + exps / a["exp_rate"]
    if p["kind"] == "optics" and a.get("fixes"):
        per_tok = 0.0
        if "r" in a["fixes"]:
            per_tok += (qh + kv_e) * hd * (math.ceil(math.log2(hd)) + 1)
        if "t" in a["fixes"]:
            per_tok += qh * a["pv_digital_keys"] * hd * 2
        ops = tokens * per_tok + (2.0 * scores if "t" in a["fixes"] else 0.0)
        logic += ops / (a["ew_rate"] * a["fix_ops_per_elem"])
    work = max(t_opt, logic, kvb / p["store_bw"])
    return (p["sync"] + work) * p.get("scale", 1.0), t_opt * p.get("scale", 1.0), kvb


def head_dims(cfg):
    """(kvh, g, hd, h) of a Qwen3 config."""
    h = cfg["hidden_size"]
    hd = cfg.get("head_dim") or h // cfg["num_attention_heads"]
    kvh = cfg["num_key_value_heads"]
    return kvh, cfg["num_attention_heads"] // kvh, hd, h


def parts_s(p, m, k, rows):
    n_opt = sum(rows)
    n = p["tile"]
    tiles = sum(math.ceil(k / n) * math.ceil(r / n) for r in rows if r > 0)
    if p["kind"] == "optics":
        core = math.ceil(tiles / p["banks"]) * (m / p["baud"] + p["t_sw"]) if n_opt else 0.0
    else:
        core = 2.0 * m * k * n_opt / (p["peak_flops"] * p["efficiency"]) if n_opt else 0.0
    return dict(link_in=p["in_bytes"] * m * k / p["link_bw"] if n_opt else 0.0, core=core,
                feed=p["w_bytes"] * k * n_opt / p["store_bw"], link_out=p["out_bytes"] * m * n_opt / p["link_bw"],
                sync=p["sync"] if n_opt else 0.0, total=service_s(p, m, k, rows))


def digest(p):
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()


# Qwen3 projection shapes: group -> (K, fused segment widths)
def shapes(cfg):
    h, i = cfg["hidden_size"], cfg["intermediate_size"]
    hd = cfg.get("head_dim") or h // cfg["num_attention_heads"]
    q, kv = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"] * hd
    return {"qkv_proj": (h, [q, kv, kv]), "o_proj": (q, [h]), "gate_up_proj": (h, [i, i]), "down_proj": (i, [h])}


def keep_rows(width, gpu_share, align=16):
    """GPU rows of one segment: the GPU keeps the first `keep` rows, a multiple of `align`."""
    if gpu_share <= 0:
        return 0
    if gpu_share >= 1:
        return width
    keep = int(round(width * gpu_share / align)) * align
    return max(align, min(width, keep))


def table(p, cfg, split, ms=(1, 16, 64, 128, 256, 512, 1024, 2048)):
    rows = []
    for g, (k, widths) in shapes(cfg).items():
        share = split[g] if isinstance(split, dict) else split
        eng = [w - keep_rows(w, share) for w in widths]
        for m in ms:
            r = parts_s(p, m, k, eng)
            rows.append(dict(group=g, M=m, K=k, gpu_share=share, engine_rows=sum(eng),
                             **{f"{a}_us": round(b * 1e6, 3) for a, b in r.items()}))
    return rows


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "write":
        over = {}
        for kv in sys.argv[3:]:
            a, b = kv.split("=", 1)
            over[a] = b if a in ("kind", "compose") else float(b)
        p = params(sys.argv[2], **over)
        p["sha256"] = digest(p)
        print(json.dumps(p, indent=1, sort_keys=True))
    elif len(sys.argv) >= 4 and sys.argv[1] == "table":
        # python3 tp_service.py table <service.json> <config.json> [gpu_share]
        p = json.load(open(sys.argv[2]))
        cfg = json.load(open(sys.argv[3]))
        share = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
        for r in table(p, cfg, share):
            print("\t".join(str(v) for v in r.values()))
    else:
        print(__doc__)
