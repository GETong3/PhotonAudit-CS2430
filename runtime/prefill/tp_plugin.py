"""PhotonAudit timed partial prefill: vLLM 0.31 general plugin (12-09).

In batches that contain prefill tokens (prefill and mixed batches), each Qwen3 projection (qkv_proj, o_proj,
gate_up_proj, down_proj) is split by output rows. The GPU computes its share with the model's own kernel (native
FP8 W8A8 CUTLASS on Hopper; a BF16 copy of the same rows on GPUs that use the weight-only Marlin path). A single-warp
timer on a side CUDA stream stands in for the external engine that computes the other rows; its wait comes from
tp_service.py (sync, link in, engine core or weight feed, link out). The next operator waits for both streams.
Pure decode batches are not touched (native FP8 with CUDA graphs).

The engine's rows are not computed: they stay zero in a persistent buffer. Tokens and logits from these runs carry no
quality information; the replay fixes every output length (ignore_eos), so timing does not depend on them.

Adapted from runtime/decode/pa_timing.py (runner hook, single-warp timer, side-stream join).

Environment
  PA_TP_MODE     native  plugin loaded, nothing routed (overhead control)
                 split   GPU share + timed engine share
                 zero    GPU share only, no timer (GPU-side cost of the split)
                 gpu0    engine computes every row (timer only; the GPU still runs attention and the rest)
                 audit   split, plus a synchronized event record per call (short runs only; perturbs timing)
                 tick    split with every engine wait set to 1 ns: the GPU share and the full CPU and launch cost of
                         the timer path, without the engine's time (control for the emulation's own overhead)
  PA_TP_LAYOUT   rows (default): every projection split by output rows; the engine's rows come back after each call.
                 mlpblock: q/k/v and o as in rows; the MLP is split by intermediate channels. The engine receives x
                 once, computes gate/up, SiLU*up and its K-slice of down for its channels and returns one partial
                 sum that the GPU adds (one input and one output transfer per MLP instead of two of each). The GPU
                 runs gate/up, SiLU*up and down only for its own channels: gate_up_proj returns the compact
                 [gate | up] of those channels, which the model's SiluAndMul splits in half as usual.
  PA_TP_SPLIT    GPU share: a number, or a JSON file {group: share}
  PA_TP_SERVICE  service JSON (tp_service.py write ...); its sha256 is checked and logged
  PA_TP_WAIT_CONTROL  wait_controls.json (timer launch offset, from wait_controls.py)
  PA_TP_MAXM     largest routed batch in tokens (default 2048 = --max-num-batched-tokens)
  PA_TP_GRAPHS   1: the server runs prefill and mixed batches in vLLM's breakable piecewise CUDA graphs
                 (VLLM_USE_BREAKABLE_CUDAGRAPH=1, cudagraph_mode FULL_AND_PIECEWISE; tp_serve.py sets both). The routed
                 path is captured into the graph segments: the plugin routes while vLLM warms up and captures a
                 PIECEWISE graph (each graph is captured for one padded token count, so its timers carry the engine
                 time of that count), and FULL (decode) graphs stay native. Python does not run inside a replayed
                 graph, so each replay adds the routed calls and engine times of its token count to the counters.
                 Attention and the KV-cache write stay eager between the segments, as in stock vLLM. Not with audit.
  PA_RESULT_DIR  output folder (route_<pid>.json, audit_<pid>.csv)

12-12 additions (plugins/pa_timed_prefill_g2; the modes above behave exactly as in plugins/pa_timed_prefill_g):
  PA_TP_MODE     size     split, but each call chooses between the balanced split (PA_TP_SPLIT) and the engine
                          computing every row (as gpu0) by its token count: PA_TP_SIZE (size_<svc>[_mlpblock].json from
                          tp_calibrate.py) lists, per projection group (the MLP block in mlpblock), the token counts for
                          which the engine-only call is predicted faster from this job's calibration. In graph mode the
                          choice is made for the padded count of each captured graph.
                 sizetick size with every engine wait set to 1 ns
                 head     the attention block split by KV heads (needs PA_TP_LAYOUT=mlpblock; the MLP as in mlpblock):
                          the GPU keeps the first PA_TP_HEADS KV heads (a number, or heads_<svc>.json from
                          tp_calibrate.py) and the g query heads of each. qkv_proj computes only their rows (packed at the
                          front, as in rows); attention runs on the GPU for those heads only (FlashAttentionImpl.forward
                          on the head-sliced query, KV cache and output; the KV-cache write still covers every head, since
                          decode needs them); o_proj computes the K-slice over those heads and adds the engine's partial
                          sum. The engine side is three timed calls per layer (tp_service.py: head_qkv_parts, attn_parts,
                          head_o_parts). The attention call is eager in graph mode (attention runs between the graph
                          segments), so its wait is computed per step from every request's tokens in the step and tokens
                          before it (the runner's CPU request state).
                 headtick head with every engine wait set to 1 ns

CPU cost per routed call matters: vLLM runs prefill eagerly, and with ~500-token chunks the per-call launch cost of
the split can exceed the GPU time it emulates. The timer is therefore compiled once and launched directly on the side
stream (no JIT dispatch, no stream-context switch), the fork and join use persistent events, and in the rows layout the
GPU's rows are written to the front of the output in one copy (the values carry no meaning; the work is the same).

route_<pid>.json is rewritten once a second by a thread of the worker (not in the serving path): step and token counts,
routed calls, and per projection group the programmed engine time, the engine core time and the weight bytes the
engine reads from its store, all cumulative. tp_serve.py copies it around each workload cell.
"""
import collections
import copy
import csv
import dataclasses
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import tp_service
from device_wait import _wait_kernel

MODE = os.environ.get("PA_TP_MODE", "native")
GRAPHS = os.environ.get("PA_TP_GRAPHS", "0") == "1"
STEMS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
ROUTE = {"real": False, "prefill": False, "pw": False}   # pw: vLLM is warming up or capturing a PIECEWISE graph
INFOS = []                           # every routed layer's pa_tp dict, in load order (graph replay accounting)
STEP_TOT = {}                        # padded token count -> per-forward counts and engine totals (graph replays)
COUNTS = collections.Counter()
TOKENS = collections.Counter()
WAITS = collections.Counter()        # engine service time (as programmed, before the launch offset) per group, ns
CORE = collections.Counter()         # engine core (compute) time per group, ns
FEEDB = collections.Counter()        # weight bytes read from the engine's store per group
LAYERS = {}
BUFS = {}
SVC = None
SVC_SHA = None
SPLIT = {}
SIDE = None
SIDE_H = None
STAMP = None
STAMP1 = None
TIMER = None
EV = {}
OFFSET_NS = 0
CACHE = {}
STATUS_THREAD = []
MAXM = int(os.environ.get("PA_TP_MAXM", "2048"))
LAYOUT = os.environ.get("PA_TP_LAYOUT", "rows")
PENDING = {"mlp": False}
ENGBUF = {}
AUDIT_ROWS = []
AUDIT_PENDING = []
TICK = MODE in ("tick", "sizetick", "headtick")
SIZE = MODE in ("size", "sizetick")
HEADM = MODE in ("head", "headtick")
SIZE_RULE = {}                       # group key -> list of [n_lo, n_hi] token counts that go engine-only
HEAD = {}                            # head modes: j (GPU KV heads), kvh, g, hd, h, layers
ATTN_STEP = {"ns": 0, "core": 0, "kvb": 0.0, "reqs": ()}
ATTN_SUB = {}                        # id(impl) -> copy with the GPU's head counts
ATTN_MD = [None, None]               # [metadata of the current step, its copy without AOT scheduler metadata]
SEQ_CHECK = {"done": 0, "ok": 0, "bad": []}


def _write_status():
    root = Path(os.environ["PA_RESULT_DIR"])
    f = root / f"route_{os.getpid()}.json"
    tmp = f.with_suffix(".tmp")
    snap = dict(mode=MODE, layout=LAYOUT, service=SVC, service_sha256=SVC_SHA, split=SPLIT, graphs=GRAPHS,
                timer_offset_ns=OFFSET_NS, timer_launch="compiled_direct", maxm=MAXM, epoch=time.time(),
                counts=dict(COUNTS), tokens=dict(TOKENS),
                programmed_ns_by_group=dict(WAITS), core_ns_by_group=dict(CORE), weight_bytes_by_group=dict(FEEDB),
                layers=dict(LAYERS))
    if SIZE:
        snap["size_rule"] = SIZE_RULE
    if HEADM:
        snap["head"] = dict(HEAD)
        snap["seq_check"] = SEQ_CHECK
        snap["attn_params"] = tp_service.ATTN
    tmp.write_text(json.dumps(snap, sort_keys=True, default=str))
    os.replace(tmp, f)


def _status_loop():
    while True:
        time.sleep(1.0)
        try:
            _write_status()
        except Exception as e:  # noqa: BLE001  (a failed status write must not stop serving)
            print("PHOTONAUDIT_TP status write failed:", repr(e)[:200], flush=True)


def _start_status_thread():
    if not STATUS_THREAD and os.environ.get("PA_RESULT_DIR"):
        t = threading.Thread(target=_status_loop, name="pa_tp_status", daemon=True)
        t.start()
        STATUS_THREAD.append(t)


def _patch_runner():
    from vllm.v1.worker.gpu import model_runner
    native = model_runner.GPUModelRunner.gather_batch_req_state

    def gather(self, scheduler_output, dummy_run, *args, **kwargs):
        out = native(self, scheduler_output, dummy_run, *args, **kwargs)
        state = out[0] if isinstance(out, tuple) else out
        real = state is not None and not dummy_run
        ROUTE["real"] = real
        ROUTE["prefill"] = bool(real and state.has_prefill)
        ROUTE["n"] = int(state.num_tokens) if real else 0
        if real:
            label = "prefill_or_mixed" if ROUTE["prefill"] else "decode"
            COUNTS[label + "_steps"] += 1
            TOKENS[label] += int(state.num_tokens)
            if HEADM and ROUTE["prefill"]:
                _attn_step(self, state)
        return out

    model_runner.GPUModelRunner.gather_batch_req_state = gather
    if GRAPHS:
        _patch_graphs()


def _attn_step(runner, state):
    """Engine attention time of this step for the engine's heads, from the runner's CPU request state: every request's
    tokens in this step (q_r) and tokens before it (k_r, the CPU mirror of num_computed_tokens)."""
    q = [int(v) for v in state.num_scheduled_tokens]
    k = [int(v) for v in runner.req_states.num_computed_tokens_np[state.idx_mapping_np]]
    reqs = tuple(zip(q, k))
    kv_e = HEAD["kvh"] - HEAD["j"]
    t, core, kvb = tp_service.attn_parts(SVC, reqs, kv_e, HEAD["g"], HEAD["hd"])
    ATTN_STEP.update(ns=round(t * 1e9), core=round(core * 1e9), kvb=kvb, reqs=reqs)


def _patch_graphs():
    """Route while a PIECEWISE graph is warmed up and captured; count the routed work of every replay."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context
    from vllm.v1.worker.gpu import cudagraph_utils as cgu
    mgr = cgu.CudaGraphManager
    native_capture, native_pw = mgr.capture, mgr.run_pw_graph

    def capture(self, create_forward_fn, *args, **kwargs):
        def create(desc, *a, **k):
            fwd = create_forward_fn(desc, *a, **k)
            pw = desc.cg_mode == CUDAGraphMode.PIECEWISE

            def run(*fa, **fk):
                ROUTE["pw"] = pw
                try:
                    return fwd(*fa, **fk)
                finally:
                    ROUTE["pw"] = False
            return run
        return native_capture(self, create, *args, **kwargs)

    def run_pw_graph(self, model, model_inputs):
        if not ROUTE["pw"] and ROUTE["real"]:  # a replay for a real step (captures run under ROUTE["pw"])
            n = get_forward_context().batch_descriptor.num_tokens
            _account_replay(n)
        return native_pw(self, model, model_inputs)

    mgr.capture = capture
    mgr.run_pw_graph = run_pw_graph


def _step_totals(n):
    """Routed calls and engine totals of one forward at n (padded) tokens, as the graph captured for n programs them."""
    tot = STEP_TOT.get(n)
    if tot is None:
        calls, waits, core, feed = (collections.Counter() for _ in range(4))
        for info in INFOS:
            calls[info["ckey"]] += 1
            if info.get("head"):
                ns, core_ns, wbytes = _engine_head(info, n)
            else:
                if info.get("block") or MODE == "zero":
                    continue
                eng_rows = _eng_rows(info, n)
                if SIZE and _engine_only(info, n):
                    calls["engine_only:" + _size_key(info)] += 1
                if not sum(eng_rows):
                    continue
                ns, core_ns, wbytes = _engine(info["group"], n, info["k"], eng_rows, info["block_gu"])
            waits[info["group"]] += ns
            core[info["group"]] += core_ns
            feed[info["group"]] += wbytes
        tot = STEP_TOT[n] = (calls, waits, core, feed)
    return tot


def _account_replay(n):
    COUNTS["graph_replays"] += 1
    COUNTS["graph_tokens_padded"] += n                  # the graph (and its timers) ran for n tokens
    COUNTS["graph_tokens_real"] += ROUTE.get("n", 0)    # tokens the step actually had
    if not ROUTE["prefill"]:
        COUNTS["graph_replays_without_prefill"] += 1      # decode batches should use FULL graphs; checked in tp_serve
    if n > MAXM:
        return
    calls, waits, core, feed = _step_totals(n)
    COUNTS.update(calls)
    WAITS.update(waits)
    CORE.update(core)
    FEEDB.update(feed)


def _load():
    global SVC, SVC_SHA, OFFSET_NS
    if MODE == "native":
        return
    raw = os.environ.get("PA_TP_SPLIT", "0.3")
    if raw.endswith(".json"):
        data = json.loads(Path(raw).read_text())
        for g in STEMS:
            SPLIT[g] = float(data[g])
    else:
        for g in STEMS:
            SPLIT[g] = float(raw)
    if MODE == "gpu0":
        for g in STEMS:
            SPLIT[g] = 0.0
    if SIZE:
        rule = json.loads(Path(os.environ["PA_TP_SIZE"]).read_text())
        if rule["layout"] != LAYOUT:
            raise RuntimeError(f"size rule for layout {rule['layout']}, run uses {LAYOUT}")
        for key, gr in rule["groups"].items():
            src = "gate_up_proj" if key == "mlpblock" else key
            if abs(gr["share"] - SPLIT[src]) > 1e-9:
                raise RuntimeError(f"size rule share {gr['share']} for {key} != PA_TP_SPLIT {SPLIT[src]}")
            SIZE_RULE[key] = [list(r) for r in gr["engine_only"]]
    if HEADM:
        if LAYOUT != "mlpblock":
            raise RuntimeError("head modes split the MLP as mlpblock; set PA_TP_LAYOUT=mlpblock")
        raw_h = os.environ["PA_TP_HEADS"]
        HEAD["j"] = int(json.loads(Path(raw_h).read_text())["gpu_kv_heads"]) if raw_h.endswith(".json") else int(raw_h)
        HEAD["layers"] = 0
    if MODE != "zero":
        path = Path(os.environ["PA_TP_SERVICE"])
        SVC = json.loads(path.read_text())
        want = SVC.pop("sha256", None)
        SVC_SHA = tp_service.digest(SVC)
        if want is not None and want != SVC_SHA:
            raise RuntimeError("service file does not match its own sha256")
        SVC["sha256"] = SVC_SHA
        wc = os.environ.get("PA_TP_WAIT_CONTROL")
        if wc:
            OFFSET_NS = int(json.loads(Path(wc).read_text())["timer_node_offset_ns"])


def _init_timer(device):
    """Side stream, persistent fork/join events, and the timer kernel compiled once and launched directly on the side
    stream (device_wait.wait_ns goes through Triton's JIT dispatch and needs a stream-context switch per call)."""
    global SIDE, SIDE_H, STAMP, STAMP1, TIMER
    SIDE = torch.cuda.Stream(device=device)
    SIDE_H = SIDE.cuda_stream
    STAMP = torch.zeros(64, dtype=torch.int64, device=device)
    STAMP1 = STAMP[:1]
    kernel = _wait_kernel[(1,)](STAMP1, 1001, num_warps=1, enable_fp_fusion=False)   # i32 target, no specialization
    if not hasattr(kernel, "__getitem__"):
        kernel = _wait_kernel.warmup(STAMP1, 1001, grid=(1,), num_warps=1, enable_fp_fusion=False)
    TIMER = kernel[(1, 1, 1)]
    for name in ("fork", "join", "mlp", "afork", "attn"):
        EV[name] = torch.cuda.Event()
    STAMP1.zero_()
    TIMER(STAMP1, 20001, stream=SIDE_H)
    torch.cuda.synchronize(device)
    if not 20001 <= int(STAMP1.item()) < 2_000_000:
        raise RuntimeError(f"timer self-check failed: {int(STAMP1.item())} ns for a 20001 ns wait")


def _size_key(info):
    return "mlpblock" if info.get("block_gu") or info.get("block") else info["group"]


def _engine_only(info, m):
    """size modes: True if this call (m token rows; the padded count in graph mode) goes to the engine alone."""
    if not SIZE:
        return False
    for lo, hi in SIZE_RULE.get(_size_key(info), ()):
        if lo <= m <= hi:
            return True
    return False


def _eng_rows(info, m):
    """Engine rows of this call: the layer's split, or every row when the size rule sends the call to the engine."""
    if _engine_only(info, m):
        return info["all_rows"]
    return info["eng_rows"]


def _engine_head(info, m):
    """(service ns, core ns, weight bytes) of a head-mode qkv or o call at m token rows."""
    key = ("head_" + info["head"], m)
    v = CACHE.get(key)
    if v is None:
        kv_e = HEAD["kvh"] - HEAD["j"]
        fn = tp_service.head_qkv_parts if info["head"] == "qkv" else tp_service.head_o_parts
        t, core, wb = fn(SVC, m, HEAD["h"], kv_e, HEAD["g"], HEAD["hd"])
        v = CACHE[key] = (round(t * 1e9), round(core * 1e9), wb)
    return v


def _engine(group, m, k, eng_rows, block):
    """(service ns, core ns, weight bytes) of one engine call, cached by (group, m) (and, in the size modes, by the
    engine rows, since one group then has two splits)."""
    key = ("mlpblock" if block else group, m)
    if SIZE:
        key = key + (sum(eng_rows),)
    v = CACHE.get(key)
    if v is None:
        if block:
            t, core, wb = tp_service.mlp_block_parts(SVC, m, k, eng_rows[0])
        else:
            t, core, wb = tp_service.call_parts(SVC, m, k, eng_rows)
        v = CACHE[key] = (round(t * 1e9), round(core * 1e9), wb)
    return v


def _prepare(self, layer, native):
    global SIDE, STAMP
    _start_status_thread()                                # worker process only; every mode, native included
    name = getattr(layer, "prefix", "")
    group = name.rsplit(".", 1)[-1]
    if MODE == "native" or group not in STEMS or name in LAYERS:
        return native(self, layer)
    w = layer.weight
    if w.dtype != torch.bfloat16 or w.device.type != "cuda":
        raise RuntimeError(f"expected BF16 device weights before quantization in {name}: {w.dtype} {w.device}")
    widths = list(layer.logical_widths)
    k = w.shape[1]
    share = SPLIT[group]
    if LAYOUT == "mlpblock" and group == "down_proj":
        return _prepare_down_block(self, layer, native, name, w, widths, k)
    if HEADM and group == "o_proj":
        return _prepare_head_o(self, layer, native, name, w, widths, k)
    keeps = [tp_service.keep_rows(width, share) for width in widths]
    if HEADM and group == "qkv_proj":
        keeps = _head_keeps(layer, widths, k)
    segs, eng_rows, begin, off = [], [], 0, 0
    for width, keep in zip(widths, keeps):
        segs.append((begin, off, keep))
        eng_rows.append(width - keep)
        begin += width
        off += keep
    keep_total = off
    kernel = type(getattr(self, "fp8_linear", None)).__name__
    bf16_rows = None
    if keep_total and kernel != "CutlassFP8ScaledMMLinearKernel":
        bf16_rows = torch.cat([w.detach()[b:b + kp] for b, _, kp in segs if kp], 0).contiguous()
    native(self, layer)                                   # quantize the full weight as in a stock run
    gpu_fn = None
    if keep_total:
        if kernel == "CutlassFP8ScaledMMLinearKernel":
            wq = layer.weight                             # (K, N) view of an (N, K) FP8 tensor
            assert wq.stride() == (1, k), (name, wq.stride())
            w_nk = wq.t()
            compact = torch.cat([w_nk[b:b + kp] for b, _, kp in segs if kp], 0).contiguous().t()
            kern = copy.copy(self.fp8_linear)
            kern.logical_output_size = compact.shape[1]
            names = kern.layer_param_names
            view = SimpleNamespace(**{names[0]: compact, names[1]: getattr(layer, names[1]),
                                      names[2]: getattr(layer, names[2], None),
                                      names[3]: getattr(layer, names[3], None)})
            gpu_fn = (lambda x, _k=kern, _v=view: _k.apply_weights(_v, x, None))
            layer.pa_tp_keep = compact
            path = "fp8_cutlass_rows"
        else:
            layer.pa_tp_keep = bf16_rows
            gpu_fn = (lambda x, _w=bf16_rows: F.linear(x, _w))
            path = "bf16_rows"
    else:
        path = "none"
    n_total = sum(widths)
    block_gu = LAYOUT == "mlpblock" and group == "gate_up_proj"
    key = ("stub", 32, w.device) if block_gu else (group, n_total, w.device)
    if key not in BUFS:                                   # stub: gate/up output when the GPU keeps no channel
        BUFS[key] = torch.zeros((MAXM, key[1] if block_gu else n_total), dtype=torch.bfloat16, device=w.device)
    if SIDE is None and MODE != "zero":
        _init_timer(w.device)                             # compile and check the timer before serving
    layer.pa_tp = dict(group=group, k=k, n=n_total, segs=segs, eng_rows=eng_rows, keep_total=keep_total,
                       gpu_fn=gpu_fn, buf=BUFS[key], block_gu=block_gu, ckey="routed:" + group)
    if SIZE:
        layer.pa_tp["all_rows"] = list(widths)
    if HEADM and group == "qkv_proj":
        layer.pa_tp["head"] = "qkv"
    INFOS.append(layer.pa_tp)
    LAYERS[name] = (f"{kernel} gpu_path={path} keep={keep_total}/{n_total} engine_rows={sum(eng_rows)}"
                    + (" layout=mlpblock compact_out" if block_gu else ""))


def _head_shape():
    """head modes: kvh, g, hd and h from the model config. Online FP8 quantizes each layer as soon as its weights are
    loaded, in checkpoint order (o_proj before q/k/v_proj), so the shape cannot come from the qkv layer first."""
    if "hd" in HEAD:
        return
    from vllm.config import get_current_vllm_config_or_none
    vc = get_current_vllm_config_or_none()
    if vc is None or vc.model_config is None:
        raise RuntimeError("head split: no current vLLM config while loading weights")
    cfg = vc.model_config.hf_text_config
    qh, kvh, h = int(cfg.num_attention_heads), int(cfg.num_key_value_heads), int(cfg.hidden_size)
    hd = int(getattr(cfg, "head_dim", None) or h // qh)
    if qh % kvh:
        raise RuntimeError(f"head split: {qh} q heads not a multiple of {kvh} KV heads")
    HEAD.update(kvh=kvh, g=qh // kvh, hd=hd, h=h)


def _head_keeps(layer, widths, k):
    """head modes: the GPU keeps the q, k and v rows of its first j KV heads (and their query heads)."""
    _head_shape()
    qh, kvh, hd = int(layer.total_num_heads), int(layer.total_num_kv_heads), int(layer.head_size)
    if widths != [qh * hd, kvh * hd, kvh * hd] or qh % kvh:
        raise RuntimeError(f"head split: unexpected qkv widths {widths} for {qh} q heads, {kvh} KV heads, dim {hd}")
    shape = dict(kvh=kvh, g=qh // kvh, hd=hd, h=k)
    if any(HEAD[a] != b for a, b in shape.items()):
        raise RuntimeError(f"head split: qkv layer {shape} does not match the model config {HEAD}")
    j = HEAD["j"]
    if not 0 <= j <= kvh:
        raise RuntimeError(f"head split: {j} GPU KV heads of {kvh}")
    return [width * j // kvh for width in widths]


def _prepare_head_o(self, layer, native, name, w, widths, k):
    """head modes: o_proj over the GPU's heads only (columns [0, j g hd) of its input: the attention call writes those
    heads' outputs packed at the front of the attention output), plus the engine's partial sum over its heads."""
    _head_shape()
    if k != HEAD["kvh"] * HEAD["g"] * HEAD["hd"] or sum(widths) != HEAD["h"]:
        raise RuntimeError(f"head split: o_proj {k} -> {sum(widths)} does not match the model config {HEAD}")
    keep_k = HEAD["j"] * HEAD["g"] * HEAD["hd"]
    kernel = type(getattr(self, "fp8_linear", None)).__name__
    bf16_cols = w.detach()[:, :keep_k].contiguous() if keep_k and kernel != "CutlassFP8ScaledMMLinearKernel" else None
    native(self, layer)
    gpu_fn, path = None, "none"
    if keep_k:
        if kernel == "CutlassFP8ScaledMMLinearKernel":
            wq = layer.weight
            assert wq.stride() == (1, k), (name, wq.stride())
            compact = wq.t()[:, :keep_k].contiguous().t()          # (keep_k, N), stride (1, keep_k)
            kern = copy.copy(self.fp8_linear)
            names = kern.layer_param_names
            view = SimpleNamespace(**{names[0]: compact, names[1]: getattr(layer, names[1]),
                                      names[2]: getattr(layer, names[2], None),
                                      names[3]: getattr(layer, names[3], None)})
            gpu_fn = (lambda x, _k=kern, _v=view: _k.apply_weights(_v, x, None))
            layer.pa_tp_keep = compact
            path = "fp8_cutlass_kslice"
        else:
            layer.pa_tp_keep = bf16_cols
            gpu_fn = (lambda x, _w=bf16_cols: F.linear(x, _w))
            path = "bf16_kslice"
    n_total = sum(widths)
    key = ("o_partial", n_total, w.device)
    if key not in ENGBUF:
        ENGBUF[key] = torch.zeros((MAXM, n_total), dtype=torch.bfloat16, device=w.device)
    if SIDE is None and MODE != "zero":
        _init_timer(w.device)
    layer.pa_tp = dict(group="o_proj", head="o", k=k, n=n_total, keep_k=keep_k, gpu_fn=gpu_fn, eng=ENGBUF[key],
                       segs=[], eng_rows=[], keep_total=keep_k, block_gu=False, ckey="routed:o_proj")
    INFOS.append(layer.pa_tp)
    HEAD["layers"] += 1
    LAYERS[name] = f"{kernel} gpu_path={path} keep_K={keep_k}/{k} layout=head j={HEAD['j']}/{HEAD['kvh']}"


def _prepare_down_block(self, layer, native, name, w, widths, k):
    """mlpblock: the GPU computes down over its own intermediate channels (the first keep_I of each of gate and up,
    i.e. columns [0, keep_I) of down's input) and adds the engine's partial sum."""
    keep_i = tp_service.keep_rows(k, SPLIT["gate_up_proj"])
    kernel = type(getattr(self, "fp8_linear", None)).__name__
    bf16_cols = w.detach()[:, :keep_i].contiguous() if keep_i and kernel != "CutlassFP8ScaledMMLinearKernel" else None
    native(self, layer)
    gpu_fn, path = None, "none"
    if keep_i:
        if kernel == "CutlassFP8ScaledMMLinearKernel":
            wq = layer.weight
            assert wq.stride() == (1, k), (name, wq.stride())
            compact = wq.t()[:, :keep_i].contiguous().t()          # (keep_I, N), stride (1, keep_I)
            kern = copy.copy(self.fp8_linear)
            names = kern.layer_param_names
            view = SimpleNamespace(**{names[0]: compact, names[1]: getattr(layer, names[1]),
                                      names[2]: getattr(layer, names[2], None),
                                      names[3]: getattr(layer, names[3], None)})
            gpu_fn = (lambda x, _k=kern, _v=view: _k.apply_weights(_v, x, None))
            layer.pa_tp_keep = compact
            path = "fp8_cutlass_kslice"
        else:
            layer.pa_tp_keep = bf16_cols
            gpu_fn = (lambda x, _w=bf16_cols: F.linear(x, _w))
            path = "bf16_kslice"
    n_total = sum(widths)
    key = ("engine_partial", n_total, w.device)
    if key not in ENGBUF:
        ENGBUF[key] = torch.zeros((MAXM, n_total), dtype=torch.bfloat16, device=w.device)
    layer.pa_tp = dict(group="down_proj", block=True, k=k, n=n_total, keep_i=keep_i, gpu_fn=gpu_fn,
                       eng=ENGBUF[key], segs=[], eng_rows=[], keep_total=keep_i, ckey="routed:down_proj")
    INFOS.append(layer.pa_tp)
    LAYERS[name] = f"{kernel} gpu_path={path} keep_I={keep_i}/{k} layout=mlpblock"


def _apply(self, layer, x, bias, native):
    info = getattr(layer, "pa_tp", None)
    if info is None:
        return native(self, layer, x, bias)
    if ROUTE["pw"]:
        pass                      # warm-up or capture of a PIECEWISE graph (prefill and mixed batches): route
    elif not ROUTE["prefill"] or torch.cuda.is_current_stream_capturing():
        return native(self, layer, x, bias)
    if bias is not None:
        raise RuntimeError("Qwen3 projections have no bias")
    m = x.numel() // x.shape[-1]
    if m > MAXM:
        COUNTS["over_maxm_calls"] += 1
        return native(self, layer, x, bias)
    group = info["group"]
    COUNTS[info["ckey"]] += 1
    if info.get("block"):
        return _down_block(info, x, m)
    if info.get("head") == "o":
        return _head_o(info, x, m)
    ns = 0
    block_gu = info["block_gu"]
    eng_only = _engine_only(info, m)                  # size modes only; False otherwise
    if info.get("head") == "qkv":
        if HEAD["j"] < HEAD["kvh"]:
            ns, core_ns, wbytes = _engine_head(info, m)
            WAITS[group] += ns
            CORE[group] += core_ns
            FEEDB[group] += wbytes
    elif MODE != "zero" and sum(info["eng_rows"]) or eng_only:
        ns, core_ns, wbytes = _engine(group, m, info["k"], info["all_rows"] if eng_only else info["eng_rows"],
                                      block_gu)
        WAITS[group] += ns
        CORE[group] += core_ns
        FEEDB[group] += wbytes
    if eng_only:
        COUNTS["engine_only:" + _size_key(info)] += 1
    programmed = max(1, ns - OFFSET_NS) if ns else 0
    if programmed and TICK:
        programmed = 1
    current = torch.cuda.current_stream()
    audit = MODE == "audit"
    if audit:
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        ev[0].record(current)
    if programmed:
        fork = EV["fork"]
        fork.record(current)
        SIDE.wait_event(fork)
        if audit:
            ev[1].record(SIDE)
        TIMER(STAMP1, programmed, stream=SIDE_H)
        if audit:
            ev[2].record(SIDE)
        EV["mlp" if block_gu else "join"].record(SIDE)
    out = info["buf"][:m]
    if info["gpu_fn"] is not None and not eng_only:
        x2d = x.reshape(m, x.shape[-1])
        if audit:
            ev[3].record(current)
        part = info["gpu_fn"](x2d)
        if block_gu:
            out = part                            # compact [gate | up] of the GPU's channels
        else:
            out[:, :info["keep_total"]].copy_(part)   # the GPU's rows, packed at the front (one copy)
        if audit:
            ev[4].record(current)
    if programmed and not block_gu:
        current.wait_event(EV["join"])
    if block_gu:
        PENDING["mlp"] = bool(programmed)         # joined in down_proj, after the GPU's own MLP share
    if audit:
        ev[5].record(current)
        AUDIT_PENDING.append((group, m, ns, programmed, info["gpu_fn"] is not None, ev))
        if len(AUDIT_PENDING) >= 256:
            _flush_audit()
    return out.view(*x.shape[:-1], out.shape[-1])


def _head_o(info, x, m):
    """head modes: o_proj over the GPU's heads plus the engine's partial sum over its heads."""
    ns = 0
    if HEAD["j"] < HEAD["kvh"]:
        ns, core_ns, wbytes = _engine_head(info, m)
        WAITS["o_proj"] += ns
        CORE["o_proj"] += core_ns
        FEEDB["o_proj"] += wbytes
    programmed = max(1, ns - OFFSET_NS) if ns else 0
    if programmed and TICK:
        programmed = 1
    current = torch.cuda.current_stream()
    if programmed:
        fork = EV["fork"]
        fork.record(current)
        SIDE.wait_event(fork)
        TIMER(STAMP1, programmed, stream=SIDE_H)
        EV["join"].record(SIDE)
    if info["gpu_fn"] is not None:
        kk = info["keep_k"]
        part = info["gpu_fn"](x.reshape(-1)[:m * kk].view(m, kk))   # the GPU heads' outputs, packed at the front
        if programmed:
            current.wait_event(EV["join"])
        part.add_(info["eng"][:m])               # the engine's partial sum (not computed: zeros)
    else:
        if programmed:
            current.wait_event(EV["join"])
        part = info["eng"][:m].clone()
    return part.view(*x.shape[:-1], info["n"])


def _md_copy(md):
    """The step's attention metadata without FA3's ahead-of-time scheduler metadata (computed for every head); one
    copy per step, shared by all layers."""
    if ATTN_MD[0] is not md:
        c = md
        if getattr(md, "scheduler_metadata", None) is not None or getattr(md, "prefix_scheduler_metadata", None) is not None:
            c = dataclasses.replace(md, scheduler_metadata=None, prefix_scheduler_metadata=None)
        ATTN_MD[0], ATTN_MD[1] = md, c
    return ATTN_MD[1]


def _seq_check(md):
    """First routed steps only (synchronizes): the CPU request state used for the engine's attention time must match
    the attention metadata (tokens per request in this step, and tokens up to the end of the step)."""
    reqs = ATTN_STEP["reqs"]
    n = len(reqs)
    seq = [int(v) for v in md.seq_lens[:n].tolist()]
    qsl = [int(v) for v in md.query_start_loc[:n + 1].tolist()]
    got = [(qsl[i + 1] - qsl[i], seq[i] - (qsl[i + 1] - qsl[i])) for i in range(n)]
    SEQ_CHECK["done"] += 1
    if got == list(reqs):
        SEQ_CHECK["ok"] += 1
    else:
        SEQ_CHECK["bad"].append(dict(cpu=list(reqs)[:8], metadata=got[:8], n=n))


def _attn_forward(native, self, layer, query, key, value, kv_cache, attn_metadata, output=None, *args, **kwargs):
    """head modes: FlashAttentionImpl.forward for the GPU's heads only, and the engine's attention as a timed wait."""
    capturing = torch.cuda.is_current_stream_capturing()
    if attn_metadata is None or capturing or not (ROUTE["pw"] or ROUTE["prefill"]):
        return native(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)
    j, g, hd, kvh = HEAD["j"], HEAD["g"], HEAD["hd"], HEAD["kvh"]
    real = ROUTE["prefill"] and not ROUTE["pw"]
    ns = 0
    if real:
        COUNTS["routed:attn"] += 1
        if j < kvh:
            ns = ATTN_STEP["ns"]
            WAITS["attn"] += ns
            CORE["attn"] += ATTN_STEP["core"]
            FEEDB["attn"] += ATTN_STEP["kvb"]
        if SEQ_CHECK["done"] < 3 and ATTN_STEP.get("checked") is not ATTN_STEP["reqs"]:
            ATTN_STEP["checked"] = ATTN_STEP["reqs"]
            _seq_check(attn_metadata)
    else:
        COUNTS["attn_warmup_calls"] += 1
    programmed = max(1, ns - OFFSET_NS) if ns else 0
    if programmed and TICK:
        programmed = 1
    current = torch.cuda.current_stream()
    if programmed:
        fork = EV["afork"]
        fork.record(current)
        SIDE.wait_event(fork)
        TIMER(STAMP1, programmed, stream=SIDE_H)
        EV["attn"].record(SIDE)
    if j:
        pair = ATTN_SUB.get(id(self))
        if pair is None or pair[0] is not self:
            if kv_cache.shape[1] != kvh or kv_cache.shape[-1] != 2 * hd:
                raise RuntimeError(f"head split: unexpected KV cache shape {tuple(kv_cache.shape)}")
            sub = copy.copy(self)
            sub.num_heads, sub.num_kv_heads, sub.num_queries_per_kv = j * g, j, g
            pair = ATTN_SUB[id(self)] = (self, sub)
        n = query.shape[0]
        out_c = output.view(-1)[:n * j * g * hd].view(n, j * g, hd)     # the GPU heads' outputs, packed at the front
        native(pair[1], layer, query[:, :j * g], None if key is None else key[:, :j],
               None if value is None else value[:, :j], kv_cache[:, :j], _md_copy(attn_metadata), out_c,
               *args, **kwargs)
    if programmed:
        current.wait_event(EV["attn"])
    return output


def _patch_attention():
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl as impl
    native = impl.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None, *args, **kwargs):
        return _attn_forward(native, self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)

    impl.forward = forward


def _down_block(info, x, m):
    current = torch.cuda.current_stream()
    if info["gpu_fn"] is not None and not _engine_only(info, m):
        if x.shape[-1] != info["keep_i"]:
            raise RuntimeError(f"mlpblock: down input width {x.shape[-1]} != GPU channels {info['keep_i']}")
        part = info["gpu_fn"](x.reshape(m, info["keep_i"]))
        if PENDING["mlp"]:
            current.wait_event(EV["mlp"])
            PENDING["mlp"] = False
        part.add_(info["eng"][:m])               # the engine's partial sum (not computed: zeros)
    else:
        if PENDING["mlp"]:
            current.wait_event(EV["mlp"])
            PENDING["mlp"] = False
        part = info["eng"][:m].clone()           # the GPU keeps no channel: the engine's sum is the output
    return part.view(*x.shape[:-1], info["n"])


def _flush_audit():
    torch.cuda.synchronize()
    for group, m, ns, programmed, has_gpu, ev in AUDIT_PENDING:
        side = ev[1].elapsed_time(ev[2]) * 1e6 if programmed else 0.0
        gpu = ev[3].elapsed_time(ev[4]) * 1e6 if has_gpu else 0.0
        total = ev[0].elapsed_time(ev[5]) * 1e6
        AUDIT_ROWS.append(dict(group=group, M=m, service_ns=ns, programmed_ns=programmed,
                               side_elapsed_ns=round(side), gpu_share_ns=round(gpu), call_ns=round(total)))
    AUDIT_PENDING.clear()
    f = Path(os.environ["PA_RESULT_DIR"]) / f"audit_{os.getpid()}.csv"
    new = not f.exists()
    with f.open("a", newline="") as h:
        wr = csv.DictWriter(h, fieldnames=list(AUDIT_ROWS[0]))
        if new:
            wr.writeheader()
        wr.writerows(AUDIT_ROWS)
    AUDIT_ROWS.clear()


def register():
    from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod as cls
    if getattr(cls, "_pa_tp_installed", False):
        return
    if MODE not in {"native", "split", "zero", "gpu0", "audit", "tick", "size", "sizetick", "head", "headtick"}:
        raise ValueError(f"unknown PA_TP_MODE {MODE}")
    if GRAPHS and MODE == "audit":
        raise ValueError("audit records events per call from Python; it cannot run inside CUDA graphs")
    if GRAPHS and os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH") != "1":
        raise ValueError("PA_TP_GRAPHS=1 needs VLLM_USE_BREAKABLE_CUDAGRAPH=1 (the routed path is not a compiled op)")
    _load()
    _patch_runner()
    if HEADM:
        _patch_attention()
    prepare, apply = cls.process_weights_after_loading, cls.apply
    cls.process_weights_after_loading = lambda self, layer: _prepare(self, layer, prepare)
    cls.apply = lambda self, layer, x, bias=None: _apply(self, layer, x, bias, apply)
    cls._pa_tp_installed = True
    if LAYOUT not in {"rows", "mlpblock"}:
        raise ValueError(f"unknown PA_TP_LAYOUT {LAYOUT}")
    print(f"PHOTONAUDIT_TP_REGISTER mode={MODE} layout={LAYOUT} split={SPLIT} service={SVC and SVC.get('name')} "
          f"offset_ns={OFFSET_NS} graphs={int(GRAPHS)} pid={os.getpid()}"
          + (f" size_rule={SIZE_RULE}" if SIZE else "") + (f" gpu_kv_heads={HEAD.get('j')}" if HEADM else ""),
          flush=True)
