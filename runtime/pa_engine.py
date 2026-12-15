"""PhotonAudit prefill engine: a prefill-only hardware type for P/D (prefill/decode) runs; with the 12-09
"decode" key also a whole-inference device (prefill and decode).

Any instance whose ``hardware`` name starts with ``PAENG`` is an engine that computes every decoder
layer of a dense GQA model's prefill (Qwen3-8B / Qwen3-32B in the study). The paired decode
instance (an H200 in the study) does the decode, and the simulator's P/D mode times the per-layer
KV sends between the two, so this module supplies only the engine's compute time.

* Parameters: ``profiler/perf/<hardware>/engine_spec.json`` (see ``load_spec``).
* Model dimensions: the model config the simulator already loads (hidden_size,
  num_attention_heads, num_key_value_heads, head_dim, intermediate_size).
* Rows outside the decoder layers (embedding, final norm, lm_head, sampler) keep the lookups of the
  perf bundle ``profiler/perf/<hardware>/<model>/<variant>``; for PAENG170 that bundle reuses
  H200fp8's CSVs.
* Called by the trace generator in the full LLMServingSim integration.

Timing model, per decoder layer, for a batch whose prefill chunks are (q_r, k_r): q_r new tokens
of request r and k_r tokens of r computed before the chunk; T = sum_r q_r:

    keff_r = k_r + q_r / 2                       keys seen by the average query (causal)
    optical matmul  ("matmul": {"kind": "optical", "banks", "tile", "baud", "t_sw"})
        t_lin  = ceil(lin_tiles / banks) * (T / baud + t_sw),  lin_tiles = sum ceil(a/tile) ceil(b/tile)
        t_attn = sum_r ceil(kvh * 2 * ceil(head_dim/tile) * ceil(keff_r/tile) / banks) * (g q_r / baud + t_sw)
        t_mm   = t_lin + t_attn
    digital matmul  ("matmul": {"kind": "digital", "macs_per_s", "eff"}), for a baseline
        t_mm   = (T * sum a b + sum_r 2 qh q_r keff_r head_dim) / (macs_per_s * eff)
      with the optional "attn_eff" (12-09; prefill calibrated to the measured H200, where BF16 attention
      reaches a smaller fraction of the FP8 peak than the projections do):
        t_mm   = T * sum a b / (macs_per_s * eff) + sum_r 2 qh q_r keff_r head_dim / (macs_per_s * attn_eff)
    logic  = T * ew_elems / ew_rate + sum_r qh q_r keff_r / exp_rate
    store  = (weight_bytes * sum a b + kv_bytes * sum_r (k_r + q_r) * 2 kv) / store_bw
    layer  = max(t_mm, logic, store) + overhead

with the projections (a, b) = qkv (h, q + 2kv), o (q, h), gate_up (h, 2i), down (i, h);
ew_elems = 4h + 2(q + kv) + 3i; q = qh head_dim; kv = kvh head_dim; g = qh / kvh. There is no link
term: the simulator times the KV sends. Ported from Tong's ceiling2.py (shapes), ceiling3.py
(engine_layer) and v3_best.py (main setting); for one chunk of 2048 tokens it equals engine_layer
with the link term removed and the KV read at kv_bytes per element.

How the time enters the trace: the layer's whole time goes on the layer's last row (down_proj for
a dense Qwen3 layer); every other row of the layer gets 1 ns, and the last row gets the rest, so
the layer total is exact. Zero is not possible: the Chakra converter emits no compute node for a
zero-time row, its PREFILL path hangs the KV send off the qkv_proj compute node (a zero-time
qkv_proj would drop the send), and it bridges only one missing row when it chains dependencies.
Because qkv_proj comes first, each layer's KV send starts when the layer starts and overlaps the
layer's compute, as the reference model's link term inside the per-layer max assumed. ASTRA-Sim
keeps one communication op in flight per NPU, so the sends of successive layers queue on the link.
All sends of an engine go to its own sender NPU over one link (``link_bw``), whatever the number of
decode GPUs, so the engine's egress is one 450 GB/s link in E2D/E4D as in S3.

Attention dataflow (12-08, audit 3.2). One pass per 48-key block, per KV head:
    1. write the block's K tile (48 keys x head_dim, ceil(head_dim/tile) tiles; t_sw each);
    2. stream the g q_r query vectors of the KV head's query group through it (g q_r / baud): scores;
    3. on the logic dies, update the running max and the running sum per query row (online softmax),
       and form exp(s - m_run);
    4. write the block's V tile and stream the g q_r probability rows through it (g q_r / baud);
       the logic dies rescale and accumulate the partial outputs when the running max moves.
So each (KV head, key block, head_dim tile) costs two tile writes and two query streams: the factor 2
in head_tiles above, and t_attn as written. The exponentials are the exp_rate term of logic. No score
or probability matrix is stored, so the store term carries only the weights and the KV.

Exact fixes ("fixes" in the spec, optical engines only):
    r  QK rotation: a head_dim-point fast Hadamard on every q and k head vector after RoPE,
       log2(head_dim) add stages + 1 sign flip per element: (qh + kvh) head_dim (log2 head_dim + 1)
       operations per token;
    t  PV split: per score one compare and one select (2 operations), and per query head the
       pv_digital_keys keys routed to digital (probability > tau) times head_dim multiply-adds
       (2 operations each). With the one-pass dataflow the routing compares exp(s - m_run) with tau,
       which catches every key whose final probability is above tau plus some that end below it;
       pv_digital_keys is a fixed cost assumption. The default 2.6 matches the 8B two-pass mean.
       A one-pass implementation can route many more keys. Adjust the setting for that schedule.
    p  projection rotation: a block-1024 fast Hadamard (10 add stages + 1 sign flip) on the inputs of
       qkv (hidden), o_proj (q width), gate/up (hidden) and down (intermediate): (2h + q + i) 11
       operations per token.
    All of it runs on the logic dies at fix_ops_per_elem operations per element of ew_rate (5), added
    to the logic term with no overlap credit:
        logic += (sum_r q_r (per_tok + 2 qh keff_r [t])) / (ew_rate fix_ops_per_elem)
    token0_digital: the projections of a sequence's first token (attention sink, large activations)
    are computed digitally on the logic dies, 2 w_elems operations per layer for every chunk that
    starts at position 0: logic += 2 w_elems / (ew_rate fix_ops_per_elem) per such chunk.
    The ADC's per-bank accumulators are dedicated hardware next to each bank, so they add power, not
    time. A digital engine ("kind": "digital", S4) needs none of this and refuses these keys.

Decode (12-09, next-phase plan section 3; optional keys, both kinds). With "decode": true the device also runs
decode, so it can be a whole-inference instance (pd_type None) or a P/D decode instance: a decode request is the
chunk (1, k_r), k_r = its tokens so far, and the formulas above apply unchanged (the store term then reads every
weight once per step plus each request's whole KV; the optical attention writes each 48-key block of K and V once
per request and streams the request's g query rows through it). A batch with decode work (a request past its
prompt, scheduling one token) is timed with the decode efficiencies
    store  = weight_bytes sum a b / (store_bw dec_w_eff) + kv_bytes sum_r (k_r + q_r) 2 kv / (store_bw dec_kv_eff)
    layer  = max(t_mm, logic, store) + dec_overhead
defaults dec_w_eff = dec_kv_eff = 1 and dec_overhead = overhead (the ideal device). The calibrated values
(notes/data_2026-12-09/serving_next/h200_decode_calib.py: what the measured H200 FP8 decode reaches) are
dec_w_eff 0.707, dec_kv_eff 0.932, dec_overhead 26.3 us per layer (small kernels plus the fixed attention part).
Prefill-only batches keep "store" and "overhead" as before, so a spec without these keys times exactly as before.
Speculative (draft) tokens are still refused. The rows outside the decoder layers (lm_head per sequence, sampler)
come from the device's perf bundle; the profiling job writes a device lm_head there.
"""
from __future__ import annotations

import atexit
import json
import math
import os
from dataclasses import dataclass

from logging import getLogger as get_logger

PREFIX = "PAENG"
SPEC_FILE = "engine_spec.json"
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PERF_ROOT = os.path.join(_REPO_ROOT, "profiler", "perf")
PROJECTIONS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
_ROW_FIELDS = 11          # a trace row: name, latency, 3 x (loc, size), comm type, comm size, tag
_TOP_KEYS = ("matmul", "store_bw", "ew_rate", "exp_rate", "overhead", "kv_bytes", "weight_bytes")
# 12-08: optional keys (optical engines only), with their defaults
_OPT_KEYS = {"fixes": "", "pv_digital_keys": 2.6, "fix_ops_per_elem": 5.0, "token0_digital": False,
             "decode": False, "dec_w_eff": 1.0, "dec_kv_eff": 1.0, "dec_overhead": None}   # 12-09: decode keys
PROJ_ROT_BLOCK = 1024
_MATMUL_KEYS = {"optical": ("banks", "tile", "baud", "t_sw"), "digital": ("macs_per_s", "eff")}
_MATMUL_OPT = {"digital": ("attn_eff",)}   # 12-09: optional matmul keys

logger = get_logger("PAEngine")
_SPECS = {}
_STATS = {"batches": 0, "tokens": 0, "layer_ns": 0, "logged": 0}


def is_engine(hardware):
    """True for a PhotonAudit prefill engine (hardware name starting with PAENG)."""
    return isinstance(hardware, str) and hardware.startswith(PREFIX)


def spec_path(hardware):
    return os.path.join(PERF_ROOT, hardware, SPEC_FILE)


def _number(raw, key, path, *, integer=False, allow_zero=False):
    value = raw.get(key)
    ok = (not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
          and (value >= 0 if allow_zero else value > 0))
    if not ok:
        what = "a nonnegative" if allow_zero else "a positive"
        raise ValueError(f"{path}: '{key}' must be {what} number, got {value!r}")
    if integer:
        if int(value) != value:
            raise ValueError(f"{path}: '{key}' must be an integer, got {value!r}")
        return int(value)
    return float(value)


def parse_spec(raw, path="<engine spec>"):
    """Validate an engine spec mapping and return it with numbers normalised.

    Keys: matmul ({"kind": "optical", "banks", "tile", "baud" [symbols/s], "t_sw" [s]} or
    {"kind": "digital", "macs_per_s", "eff"}), store_bw [B/s], ew_rate [elements/s],
    exp_rate [exponentials/s], overhead [s per layer per batch], kv_bytes and weight_bytes [B per
    element]. Optional, optical only (12-08): fixes (letters of "rtp", default ""), pv_digital_keys
    (default 2.6), fix_ops_per_elem (default 5), token0_digital (default false). Keys starting with
    "_" are comments. Anything else is refused, so a typo cannot silently fall back to a default.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a JSON object")
    unknown = sorted(k for k in raw if k not in _TOP_KEYS and k not in _OPT_KEYS and not str(k).startswith("_"))
    missing = [k for k in _TOP_KEYS if k not in raw]
    if unknown or missing:
        raise ValueError(f"{path}: unknown keys {unknown}, missing keys {missing}")
    mm_raw = raw["matmul"]
    kind = mm_raw.get("kind") if isinstance(mm_raw, dict) else None
    if kind not in _MATMUL_KEYS:
        raise ValueError(f"{path}: matmul.kind must be one of {sorted(_MATMUL_KEYS)}, got {kind!r}")
    allowed = set(_MATMUL_KEYS[kind]) | set(_MATMUL_OPT.get(kind, ())) | {"kind"}
    unknown = sorted(k for k in mm_raw if k not in allowed and not str(k).startswith("_"))
    if unknown:
        raise ValueError(f"{path}: unknown matmul keys {unknown} for kind {kind!r}")
    mpath = f"{path} matmul"
    if kind == "optical":
        matmul = {"kind": kind,
                  "banks": _number(mm_raw, "banks", mpath, integer=True),
                  "tile": _number(mm_raw, "tile", mpath, integer=True),
                  "baud": _number(mm_raw, "baud", mpath),
                  "t_sw": _number(mm_raw, "t_sw", mpath, allow_zero=True)}
    else:
        matmul = {"kind": kind,
                  "macs_per_s": _number(mm_raw, "macs_per_s", mpath),
                  "eff": _number(mm_raw, "eff", mpath)}
        if "attn_eff" in mm_raw:
            matmul["attn_eff"] = _number(mm_raw, "attn_eff", mpath)
            if matmul["attn_eff"] > 1:
                raise ValueError(f"{mpath}: 'attn_eff' is a fraction of macs_per_s, at most 1, "
                                 f"got {matmul['attn_eff']!r}")
    spec = {"matmul": matmul}
    for key in ("store_bw", "ew_rate", "exp_rate", "kv_bytes", "weight_bytes"):
        spec[key] = _number(raw, key, path)
    spec["overhead"] = _number(raw, "overhead", path, allow_zero=True)
    fixes = raw.get("fixes", _OPT_KEYS["fixes"])
    if not isinstance(fixes, str) or any(c not in "rtp" for c in fixes) or len(set(fixes)) != len(fixes):
        raise ValueError(f"{path}: 'fixes' must be a string of distinct letters from 'rtp', got {fixes!r}")
    token0 = raw.get("token0_digital", _OPT_KEYS["token0_digital"])
    if not isinstance(token0, bool):
        raise ValueError(f"{path}: 'token0_digital' must be true or false, got {token0!r}")
    if kind != "optical" and (fixes or token0):
        raise ValueError(f"{path}: 'fixes' and 'token0_digital' describe the optical engine; a digital "
                         f"engine computes every token exactly and takes neither")
    spec["fixes"] = "".join(sorted(fixes, key="rtp".index))
    spec["token0_digital"] = token0
    spec["pv_digital_keys"] = _number(dict(_OPT_KEYS, **raw), "pv_digital_keys", path, allow_zero=True)
    spec["fix_ops_per_elem"] = _number(dict(_OPT_KEYS, **raw), "fix_ops_per_elem", path)
    decode = raw.get("decode", False)
    if not isinstance(decode, bool):
        raise ValueError(f"{path}: 'decode' must be true or false, got {decode!r}")
    dec_keys = [k for k in ("dec_w_eff", "dec_kv_eff", "dec_overhead") if k in raw]
    if dec_keys and not decode:
        raise ValueError(f"{path}: {dec_keys} describe decode timing; set \"decode\": true or drop them")
    spec["decode"] = decode
    for key in ("dec_w_eff", "dec_kv_eff"):
        val = _number(dict(_OPT_KEYS, **raw), key, path)
        if val > 1:
            raise ValueError(f"{path}: '{key}' is a fraction of store_bw, at most 1, got {val!r}")
        spec[key] = val
    spec["dec_overhead"] = (spec["overhead"] if raw.get("dec_overhead") is None
                            else _number(raw, "dec_overhead", path, allow_zero=True))
    return spec


def load_spec(hardware):
    """The engine spec of ``hardware``, read once from profiler/perf/<hardware>/engine_spec.json."""
    if hardware not in _SPECS:
        path = spec_path(hardware)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{hardware!r} names a PhotonAudit prefill engine (prefix {PREFIX}), but {path} "
                f"does not exist. Use a study specification from data/systems.")
        with open(path) as f:
            _SPECS[hardware] = parse_spec(json.load(f), path)
        logger.warning("pa_engine: %s spec from %s: %s", hardware, path, _SPECS[hardware])
    return _SPECS[hardware]


@dataclass(frozen=True)
class Dims:
    hidden: int
    q: int          # query width, qh * head_dim
    kv: int         # K (or V) width, kvh * head_dim
    inter: int
    head_dim: int
    qh: int
    kvh: int


def model_dims(config):
    """Engine dimensions from an HF-style model config (dense GQA decoder)."""
    hidden = int(config["hidden_size"])
    qh = int(config["num_attention_heads"])
    kvh = int(config.get("num_key_value_heads") or qh)
    head_dim = int(config.get("head_dim") or hidden // qh)
    inter = int(config["intermediate_size"])
    if qh % kvh:
        raise ValueError(f"num_attention_heads {qh} is not a multiple of num_key_value_heads {kvh}")
    return Dims(hidden, qh * head_dim, kvh * head_dim, inter, head_dim, qh, kvh)


def linear_shapes(d):
    """(name, in, out) of the four projections of one layer."""
    return (("qkv_proj", d.hidden, d.q + 2 * d.kv), ("o_proj", d.q, d.hidden),
            ("gate_up_proj", d.hidden, 2 * d.inter), ("down_proj", d.inter, d.hidden))


def ew_elems(d):
    """Elementwise operations per token per layer on the engine's logic."""
    return 4 * d.hidden + 2 * (d.q + d.kv) + 3 * d.inter


def fix_ops(spec, dims, chunks):
    """Logic-die operations per layer for the exact fixes and token 0 (see module doc): (fix, token0)."""
    fx = spec.get("fixes", "")
    T = sum(q for q, _ in chunks)
    fix = 0.0
    if fx:
        hd = dims.head_dim
        per_tok = 0.0
        if "r" in fx:
            per_tok += (dims.qh + dims.kvh) * hd * (math.ceil(math.log2(hd)) + 1)
        if "t" in fx:
            per_tok += dims.qh * spec.get("pv_digital_keys", _OPT_KEYS["pv_digital_keys"]) * hd * 2
        if "p" in fx:
            per_tok += (2 * dims.hidden + dims.q + dims.inter) * (math.ceil(math.log2(PROJ_ROT_BLOCK)) + 1)
        fix = T * per_tok
        if "t" in fx:
            fix += 2 * dims.qh * sum(q * (k + q / 2) for q, k in chunks)
    token0 = 0.0
    if spec.get("token0_digital"):
        w_elems = sum(a * b for _, a, b in linear_shapes(dims))
        token0 = 2.0 * w_elems * sum(1 for _, k in chunks if k == 0)
    return fix, token0


def layer_terms(spec, dims, chunks, decode=False):
    """Per-layer time terms in seconds for chunks [(q_r, k_r), ...] (see module doc); decode=True: the batch has
    decode work, timed with the decode efficiencies and overhead."""
    chunks = [(int(q), int(k)) for q, k in chunks]
    if not chunks or any(q <= 0 or k < 0 for q, k in chunks):
        raise ValueError(f"engine chunks must be (q > 0, k >= 0) pairs, got {chunks}")
    T = sum(q for q, _ in chunks)
    shapes = [(a, b) for _, a, b in linear_shapes(dims)]
    w_elems = sum(a * b for a, b in shapes)
    keff = [k + q / 2 for q, k in chunks]
    mm = spec["matmul"]
    out = {"T": T, "lin": 0.0, "attn": 0.0}
    if mm["kind"] == "optical":
        tile, banks = mm["tile"], mm["banks"]
        lin_tiles = sum(math.ceil(a / tile) * math.ceil(b / tile) for a, b in shapes)
        out["lin"] = math.ceil(lin_tiles / banks) * (T / mm["baud"] + mm["t_sw"])
        g = dims.qh // dims.kvh
        head_tiles = dims.kvh * 2 * math.ceil(dims.head_dim / tile)
        out["attn"] = sum(math.ceil(head_tiles * math.ceil(ke / tile) / banks) * (g * q / mm["baud"] + mm["t_sw"])
                          for (q, _), ke in zip(chunks, keff))
        out["mm"] = out["lin"] + out["attn"]
    else:   # Split the digital work even when both terms have equal efficiency.
        out["lin"] = T * w_elems / (mm["macs_per_s"] * mm["eff"])
        out["attn"] = (sum(2 * dims.qh * q * ke * dims.head_dim for (q, _), ke in zip(chunks, keff))
                       / (mm["macs_per_s"] * mm.get("attn_eff", mm["eff"])))
        out["mm"] = out["lin"] + out["attn"]
    out["logic"] = (T * ew_elems(dims) / spec["ew_rate"]
                    + sum(dims.qh * q * ke for (q, _), ke in zip(chunks, keff)) / spec["exp_rate"])
    f_ops, t0_ops = fix_ops(spec, dims, chunks)
    op_rate = spec["ew_rate"] * spec.get("fix_ops_per_elem", _OPT_KEYS["fix_ops_per_elem"])
    out["fix"] = f_ops / op_rate
    out["token0"] = t0_ops / op_rate
    out["logic"] += out["fix"] + out["token0"]
    w_bytes = spec["weight_bytes"] * w_elems
    kv_bytes = spec["kv_bytes"] * sum((k + q) * 2 * dims.kv for q, k in chunks)
    out["w_bytes"], out["kv_bytes"] = w_bytes, kv_bytes     # 12-09: for the energy model (stats below)
    if decode:
        out["store"] = (w_bytes / spec.get("dec_w_eff", 1.0) + kv_bytes / spec.get("dec_kv_eff", 1.0)) / spec["store_bw"]
        out["overhead"] = spec.get("dec_overhead", spec["overhead"])
    else:
        out["store"] = (w_bytes + kv_bytes) / spec["store_bw"]
        out["overhead"] = spec["overhead"]
    out["layer"] = max(out["mm"], out["logic"], out["store"]) + out["overhead"]
    return out


def layer_seconds(spec, dims, chunks, decode=False):
    return layer_terms(spec, dims, chunks, decode)["layer"]


def check_instance(hardware, tp_size, pp_size, pd_type, enable_attn_offloading=False,
                   enable_sub_batch_interleaving=False):
    """Refuse configurations the engine model does not describe (called once per trace)."""
    problems = []
    spec = load_spec(hardware)
    if spec.get("decode"):
        if pd_type not in (None, "prefill", "decode"):
            problems.append(f"pd_type={pd_type!r}: a decode-capable device is a whole-inference instance (pd_type "
                            f"None) or one side of a P/D cluster")
    elif pd_type != "prefill":
        problems.append(f"pd_type={pd_type!r}: the engine runs prefill only, so it must be the prefill "
                        f"instance of a P/D cluster (pd_type 'prefill') with a GPU decode instance; give the "
                        f"spec \"decode\": true for a device that also decodes")
    if int(tp_size or 1) != 1 or int(pp_size or 1) != 1:
        problems.append(f"tp_size={tp_size}, pp_size={pp_size}: the engine is one device (TP=PP=1)")
    if enable_attn_offloading or enable_sub_batch_interleaving:
        problems.append("attention offloading / sub-batch interleaving are GPU-side options")
    if problems:
        raise ValueError(f"{hardware} (PhotonAudit prefill engine): " + "; ".join(problems))
    load_spec(hardware)


def batch_chunks(hardware, batch):
    """(q_r, k_r) of every request in the batch and whether the batch has decode work (12-09: a spec with
    "decode": true accepts it; otherwise it is refused as before).

    On a P/D prefill instance every scheduled request is still in its prompt (``is_init``): a
    request leaves the instance the step its prefill completes. A step of exactly one token is
    filed by the scheduler under the decode lists (e.g. the last token of a 2049-token prompt),
    but it is still prompt work, so it is taken here as a chunk (1, k). A request past its prompt
    is decode work: refused by a prefill-only spec, taken as the chunk (1, k) by a "decode" spec (12-09; a
    recomputed chunk of more than one token after preemption counts as prompt work). Draft tokens always raise.
    """
    reqs = list(getattr(batch, "requests", None) or [])
    qs = list(getattr(batch, "q_list", None) or [])
    ks = list(getattr(batch, "k_list", None) or [])
    if not reqs or not (len(reqs) == len(qs) == len(ks)):
        raise RuntimeError(f"{hardware}: batch #{getattr(batch, 'batch_id', '?')} has {len(reqs)} requests, "
                           f"{len(qs)} q entries and {len(ks)} k entries; the engine needs one (q, k) "
                           f"per request")
    spec_sched = getattr(batch, "spec_scheduled", None) or {}
    drafts = [r.id for r in reqs if spec_sched.get(r.id, 0)]
    decoding = [r.id for r, q in zip(reqs, qs) if not r.is_init and int(q) == 1]
    recompute = [r.id for r, q in zip(reqs, qs) if not r.is_init and int(q) != 1]
    if drafts:
        raise RuntimeError(f"{hardware}: batch #{batch.batch_id} has speculative (draft) tokens for requests "
                           f"{drafts}; the engine model has no verification step")
    if (decoding or recompute) and not load_spec(hardware).get("decode"):
        decoding = decoding + recompute
        raise RuntimeError(
            f"{hardware} is a prefill-only engine, but batch #{batch.batch_id} has decode work for "
            f"requests {decoding} (prompt already finished, or speculative tokens). The engine must be "
            f"the prefill instance of a P/D cluster; decode belongs on the decode instance.")
    n_pre = sum(batch.prefill_q_list) + len(batch.decode_k_list)
    if n_pre != sum(qs):
        raise RuntimeError(f"{hardware}: batch #{batch.batch_id} q_list sums to {sum(qs)} but the "
                           f"prefill/decode lists hold {n_pre} tokens")
    return [(int(q), int(k)) for q, k in zip(qs, ks)], bool(decoding)


def rewrite_block(ctx, bctx, lines, power_acc=None):
    """Put the engine's layer time on one decoder layer's rows (see module doc). Returns new rows."""
    if ctx.is_moe or ctx.enable_attn_offloading or ctx.tp_size != 1 or ctx.pp_size != 1:
        raise RuntimeError(f"{ctx.hardware}: the engine supports dense models at TP=PP=1 without "
                           f"attention offloading")
    chunks, has_decode = batch_chunks(ctx.hardware, bctx.batch)
    names = [row[0] for row in lines]
    if any(len(row) != _ROW_FIELDS for row in lines):
        raise RuntimeError(f"{ctx.hardware}: unexpected marker rows in a decoder layer: {names}")
    if any(names.count(p) != 1 for p in PROJECTIONS) or "attention" not in names:
        raise RuntimeError(f"{ctx.hardware}: a decoder layer must have one each of {PROJECTIONS} and "
                           f"an attention row; got {names}")
    terms = layer_terms(load_spec(ctx.hardware), model_dims(ctx.config), chunks, decode=has_decode)
    n = len(lines)
    total = max(int(round(terms["layer"] * 1e9)), n)
    out = [(row[0], "1") + tuple(row[2:]) for row in lines[:-1]]
    last = lines[-1]
    out.append((last[0], str(total - (n - 1))) + tuple(last[2:]))
    if power_acc is not None:
        power_acc.npu_latencies_ns[:] = [int(row[1]) for row in out]
    st = _STATS
    if not getattr(bctx, "_pa_engine_counted", False):    # a block is reused for every layer
        bctx._pa_engine_counted = True
        if st["batches"] == 0:
            atexit.register(_report)
        st["batches"] += 1
        st["tokens"] += terms["T"]
        st["decode_batches"] = st.get("decode_batches", 0) + int(has_decode)
        st["layer_ns"] += total * int(ctx.config["num_hidden_layers"])
        # 12-09: totals per batch kind for the energy model (notes/serving_next_2026-12-09.md): "prefill" (no
        # decode work), "decode" (only decode work), "mixed"; times summed over the decoder layers
        n_dec = sum(1 for r, q in zip(bctx.batch.requests, bctx.batch.q_list) if not r.is_init and int(q) == 1)
        kind = "decode" if n_dec == len(chunks) else ("mixed" if n_dec else "prefill")
        nl = int(ctx.config["num_hidden_layers"])
        acc = st.setdefault("kinds", {}).setdefault(kind, dict.fromkeys(
            ("batches", "tokens", "decode_tokens", "layer_ns", "mm_ns", "logic_ns", "store_ns", "w_bytes",
             "kv_bytes"), 0))
        acc["batches"] += 1
        acc["tokens"] += terms["T"]
        acc["decode_tokens"] += n_dec
        acc["layer_ns"] += total * nl
        for key in ("mm", "logic", "store"):
            acc[key + "_ns"] += terms[key] * 1e9 * nl
        acc["w_bytes"] += terms["w_bytes"] * nl
        acc["kv_bytes"] += terms["kv_bytes"] * nl
    first_dec = has_decode and not st.get("logged_dec")   # 12-09: also log the first decode batch
    if (st["logged"] < 3 or first_dec) and not getattr(bctx, "_pa_engine_logged", False):
        bctx._pa_engine_logged = True
        st["logged"] += 1
        st["logged_dec"] = st.get("logged_dec", False) or has_decode
        us = {k: terms[k] * 1e6 for k in ("mm", "lin", "attn", "logic", "fix", "token0", "store", "overhead",
                                          "layer")}
        logger.warning(
            "pa_engine: %s batch #%d%s chunks(q,k)=%s T=%d: layer %.3f us = max(mm %.3f [lin %.3f + attn %.3f], "
            "logic %.3f [fixes %s %.3f, token0 %.3f], store %.3f) + %.3f; %d ns on %s, 1 ns on %d other rows, "
            "x %d layers",
            ctx.hardware, bctx.batch.batch_id, " (decode)" if has_decode else "", chunks[:8], terms["T"], us["layer"],
            us["mm"], us["lin"],
            us["attn"], us["logic"], load_spec(ctx.hardware).get("fixes") or "-", us["fix"], us["token0"],
            us["store"], us["overhead"], total - (n - 1), last[0], n - 1, int(ctx.config["num_hidden_layers"]))
    return out


def _report():
    st = _STATS
    logger.warning("pa_engine: %d engine batches (%d with decode work), %d tokens, decoder-layer time %.3f ms",
                   st["batches"], st.get("decode_batches", 0), st["tokens"], st["layer_ns"] / 1e6)
    logger.warning("pa_engine stats %s", json.dumps(st.get("kinds", {}), sort_keys=True))
