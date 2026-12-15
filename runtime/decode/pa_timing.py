"""vLLM 0.31 timing-only emulation of independent GPU and optical row paths."""
import collections
import csv
import functools
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from device_wait import wait_ns
from service_variants import COMPILED_SERVICES,GRAPH_SERVICES


ARM = os.environ.get("PA_TIMING_MODE", "baseline")
MODE = "compiled_selective" if ARM in COMPILED_SERVICES else ARM
if ARM in GRAPH_SERVICES:
    MODE="graph_selective"
if ARM == "phase_fixture":
    MODE="hybrid_calibrated"
if ARM=="graph_phase_fixture":
    MODE="graph_selective"
PHASE_TEST=ARM in {"phase_fixture","graph_phase_fixture"}
SIDE_VARIANT = (COMPILED_SERVICES|GRAPH_SERVICES).get(ARM,"optics")
STEMS = {"qkv_proj", "o_proj", "gate_up_proj", "down_proj"}
COUNTS = collections.Counter()
PHASE = collections.Counter()
LAST_LOG = 0.
SERVICE = {}
SIDE = None
STAMP = None
CAPTURED = set()
CAPTURE_M = None
TIMER_OFFSET_NS = 0
INITIALIZED = {}
PROFILE_LAYERS = collections.defaultdict(list)
PROFILE_DONE = False
POLICY = {}
POLICY_SHA = None
STOCK_ENGINE = MODE.startswith("compiled_") or MODE=="graph_selective"
NATIVE_LAYER = {}
RECORDED_LAYOUTS = set()
RECORDED_GRAPHS = set()
RECORDED_WAITS = {}
ACTIVE_M = set()
SPARSE = None


def _write_status():
    global LAST_LOG
    LAST_LOG = time.monotonic()
    root = Path(os.environ["PA_RESULT_DIR"])
    if os.environ.get("PA_WINDOW_SNAPSHOTS")=="1":
        from window_snapshot import start_worker
        start_worker(root,COUNTS)
    file = root / f"route_{os.getpid()}.json"
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps({"mode": ARM, "service_variant": SIDE_VARIANT, "counts": COUNTS,"phase_fixture_counts":PHASE,
                                "endpoint_wait_policy":("per_depth_observed_traffic_max" if SPARSE else "zero_programmed_ns" if ARM in {"graph_selective_zero","compiled_selective_zero"} else "from_service_table"),
                                "captured_wait_program_ns":RECORDED_WAITS,
                                "sparse_depths":SPARSE.OBSERVED if SPARSE else {},
                                "captured_groups": sorted(CAPTURED), "layers": INITIALIZED,
                                "policy_sha256": POLICY_SHA,
                                "stream_capture_layouts": sorted(RECORDED_LAYOUTS),
                                "full_graph_programs": sorted(RECORDED_GRAPHS),
                                "policy_enabled": sorted(f"{g}:M{m}" for (g,m), layout in POLICY.items() if layout != "native"),
                                "policy_layout": {f"{g}:M{m}":value for (g,m),value in POLICY.items()}},
                               sort_keys=True))
    os.replace(temp, file)


def _patch_dispatch():
    # vLLM 0.31's default V2 runner calls the model with forward mode NONE
    # even while capturing a full graph. The enclosing descriptor identifies
    # the graph; the CPU scheduler selects it again for real decode requests.
    from vllm.v1.worker.gpu import model_runner
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    gather_native = model_runner.GPUModelRunner.gather_batch_req_state
    dispatch_native = model_runner.dispatch_cg_and_sync_dp
    capture_native = CudaGraphManager.capture
    routing = {"real": False, "eligible": False}

    def gather(self, scheduler_output, dummy_run):
        state, uniform = gather_native(self, scheduler_output, dummy_run)
        routing["real"] = state is not None and not dummy_run
        routing["eligible"] = bool(routing["real"] and not state.has_prefill and
                                   uniform == 1 and state.num_tokens <= 64 and
                                   not scheduler_output.scheduled_spec_decode_tokens)
        if PHASE_TEST and routing["real"]:
            tags=[]
            if state.has_prefill:
                npre=int(state.is_prefilling_np.sum())
                tags.append("prefill" if npre==len(state.req_ids) else "mixed")
                if state.prefill_runs_as_decode_np is not None and bool(state.prefill_runs_as_decode_np.any()):
                    tags.append("cached_one_token_prefill")
            elif state.num_tokens>64:
                tags.append("decode_over_64")
            else:
                tags.append("eligible_decode")
            routing["phase_tags"]=tags
        if routing["real"] and not routing["eligible"]:
            uniform = None
        return state, uniform

    def dispatch(manager, num_reqs, num_tokens, uniform_token_count, *args, **kwargs):
        if routing["real"] and not routing["eligible"] and not STOCK_ENGINE:
            kwargs["need_eager"] = True
            kwargs["uniform_decode"] = False
        result = dispatch_native(manager, num_reqs, num_tokens, uniform_token_count, *args, **kwargs)
        if routing["real"]:
            desc = result[0]
            full = desc.cg_mode.name == "FULL"
            uniform_graph = full and desc.uniform_token_count == 1
            if uniform_graph and not routing["eligible"]:
                raise RuntimeError(f"prefill/mixed batch reached full decode graph: {num_tokens}/{num_reqs}")
            label = "decode_graph" if uniform_graph else "decode_nograph" if routing["eligible"] else "gpu_prefill_or_mixed"
            key = f"{label}:M{num_tokens}:P{desc.num_tokens}"
            COUNTS[key] += 1
            if PHASE_TEST:
                for tag in routing["phase_tags"]:
                    PHASE[f"{tag}|{label}"]+=1
            # Writing on the first transition also audits sub-second fixture runs.
            if PHASE_TEST or (COUNTS[key] == 1 and label != "gpu_prefill_or_mixed") or time.monotonic() - LAST_LOG > 2:
                _write_status()
        return result

    def capture(self, create_forward_fn, *args, **kwargs):
        global PROFILE_DONE
        if MODE in {"operator_profile", "layout_check"} and not PROFILE_DONE:
            if MODE == "layout_check":
                from layout_check import check_model_layouts
                check_model_layouts(PROFILE_LAYERS, SIDE, STAMP)
            else:
                from operator_profile import profile_model
                profile_model(PROFILE_LAYERS, SERVICE, TIMER_OFFSET_NS, SIDE, STAMP)
            PROFILE_DONE = True
        def decorate(desc, *a, **kw):
            fn = create_forward_fn(desc, *a, **kw)
            def run(mode):
                global CAPTURE_M
                previous = CAPTURE_M
                if desc.cg_mode.name == "FULL" and desc.uniform_token_count == 1 and desc.num_tokens <= 64:
                    CAPTURE_M = desc.num_tokens
                try:
                    return fn(mode)
                finally:
                    CAPTURE_M = previous
            return run
        return capture_native(self, decorate, *args, **kwargs)

    model_runner.GPUModelRunner.gather_batch_req_state = gather
    model_runner.dispatch_cg_and_sync_dp = dispatch
    CudaGraphManager.capture = capture


def _load_service():
    global TIMER_OFFSET_NS, POLICY_SHA
    if MODE in {"hybrid_calibrated", "hybrid_direct", "operator_profile", "compiled_selective","graph_selective"} or MODE.startswith("selective_"):
        data=json.loads(Path(os.environ["PA_WAIT_CONTROL"]).read_text())
        TIMER_OFFSET_NS=data["timer_node_offset_ns"]
        if not data["validation"]:
            raise RuntimeError("missing held-out timer calibration checks")
    if MODE.startswith("selective_") or MODE in {"compiled_selective","graph_selective"}:
        path=Path(os.environ["PA_POLICY"])
        POLICY_SHA=hashlib.sha256(path.read_bytes()).hexdigest()
        if POLICY_SHA != os.environ["PA_POLICY_SHA"]:
            raise RuntimeError("Selective operator policy changed on disk")
        with path.open() as source:
            for r in csv.DictReader(source):
                key=(r["group"], int(r["captured_M"]))
                if key in POLICY:
                    raise RuntimeError(f"invalid policy row {key}")
                if MODE == "selective_mixed":
                    POLICY[key] = {"native_fp8":"native","parallel_gather":"gather",
                                   "parallel_direct":"direct"}[r["implementation"]]
                else:
                    if r["selected"] not in {"0","1"}:
                        raise RuntimeError(f"invalid binary decision {key}")
                    layout = "direct" if MODE in {"compiled_selective","graph_selective"} else MODE.removeprefix("selective_")
                    POLICY[key] = layout if r["selected"] == "1" else "native"
        if set(POLICY) != {(g,m) for g in STEMS for m in range(1,33)}:
            raise RuntimeError("Expected exactly 128 profiled group/shape decisions")
        ACTIVE_M.update(m for (_,m),layout in POLICY.items() if layout!="native")
    rows = csv.DictReader(Path(os.environ["PA_SERVICE_TABLE"]).open())
    for r in rows:
        if r["variant"] == SIDE_VARIANT and r["model"] == os.environ["PA_MODEL_KEY"]:
            SERVICE[(r["group"], int(r["tokens"]))] = r
    if len(SERVICE) != 4 * 64:
        raise RuntimeError(f"incomplete service table: {len(SERVICE)}")


def _prepare(self, layer, native):
    global SIDE, STAMP
    name = getattr(layer, "prefix", "")
    group = name.rsplit(".", 1)[-1]
    if SPARSE and group in STEMS:
        if name in INITIALIZED:
            raise RuntimeError(f"Unexpected duplicate sparse-layer preprocessing {name}")
        INITIALIZED[name] = type(self.fp8_linear).__name__
        if name in SPARSE.ENABLED:
            NATIVE_LAYER[name]=(self,layer)
            SPARSE.allocate(layer,name)
            INITIALIZED[name]+=" retained=1536 total=5120 sparse_down=true"
        return native(self,layer)
    if group in STEMS and name not in INITIALIZED:
        INITIALIZED[name] = type(self.fp8_linear).__name__
        if MODE.startswith("compiled_"):
            NATIVE_LAYER[name]=(self, layer)
        if MODE=="graph_selective" and not any(g==group and route!="native" for (g,_),route in POLICY.items()):
            return native(self,layer)
        if MODE not in {"baseline", "compiled_native"}:
            weight = layer.weight
            if weight.dtype != torch.bfloat16 or weight.device.type != "cuda":
                raise RuntimeError(f"expected the original BF16 device weights for {name}: {weight.dtype} {weight.device}")
            segments, gather, physical_segments = [], [], []
            begin = offset = 0
            for width in layer.logical_widths:
                keep = width - round(width * .70)
                segments.append(weight.detach()[begin:begin + keep])
                physical_segments.append((begin, offset, keep))
                # Fill the virtual rows using finite values from the same logical projection.
                # Their values have no quality interpretation. Every request length is fixed externally.
                gather.extend(offset + i % keep for i in range(width))
                offset += keep
                begin += width
            compact = torch.cat(segments, 0)
            if os.environ.get("PA_TINY") != "1":
                expected = SERVICE[(group, 1)]
                if offset != int(expected["gpu_rows"]) or begin != int(expected["total_rows"]):
                    raise RuntimeError(f"row ownership mismatch for {name}: {offset}/{begin}")
            align = (-offset) % 8
            layer.pa_retained_weight = F.pad(compact, (0, 0, 0, align)) if align else compact
            layer.pa_return_map = torch.tensor(gather, dtype=torch.long, device=weight.device)
            if MODE in {"hybrid_direct", "operator_profile", "selective_direct", "selective_mixed", "layout_check", "compiled_selective", "graph_selective"}:
                layer.pa_physical_segments = physical_segments
                layer.pa_destination = weight.new_zeros((64, begin))
            if MODE in {"operator_profile", "layout_check"}:
                PROFILE_LAYERS[group].append((self, layer, NATIVE_APPLY))
            if SIDE is None:
                SIDE = torch.cuda.Stream()
                STAMP = torch.empty(1, dtype=torch.int64, device=weight.device)
                wait_ns(STAMP, 1000)
            INITIALIZED[name] += f" retained={offset} padded={align} total={begin}"
    return native(self, layer)


def _apply(self, layer, x, bias, native):
    if SPARSE and getattr(layer,"prefix","") not in SPARSE.ENABLED:
        return native(self,layer,x,bias)
    if MODE=="graph_selective" and torch.compiler.is_compiling():
        return native(self,layer,x,bias)
    group = getattr(layer, "prefix", "").rsplit(".", 1)[-1]
    if MODE=="graph_selective" and (CAPTURE_M not in ACTIVE_M or POLICY.get((group,CAPTURE_M),"native")=="native"):
        return native(self,layer,x,bias)
    if MODE.startswith("compiled_") and group in STEMS:
        if bias is not None:
            raise RuntimeError("Qwen3 projections have no bias")
        return torch.ops.pa_hardware.project(x, layer.prefix, sum(layer.logical_widths))
    return _execute(self,layer,x,bias,native,group)


def _execute(self, layer, x, bias, native, group):
    if SPARSE:
        if layer.prefix not in SPARSE.ENABLED or CAPTURE_M != 1:
            return native(self,layer,x,bias)
        if bias is not None or x.numel()!=x.shape[-1]:
            raise RuntimeError("Sparse capture must contain one bias-free down projection row")
        CAPTURED.add("down_proj:M1")
        value=SPARSE.run(layer,x,TIMER_OFFSET_NS)
        if torch.cuda.is_current_stream_capturing():
            RECORDED_LAYOUTS.add("down_proj:M1:direct")
            RECORDED_WAITS[layer.prefix+":M1"]=SPARSE.OBSERVED[layer.prefix]["capture_programmed_ns"]
        return value
    if MODE == "compiled_native" and CAPTURE_M is not None and torch.cuda.is_current_stream_capturing():
        RECORDED_LAYOUTS.add(f"{group}:M{CAPTURE_M}:native")
    if MODE == "compiled_native":
        return native(self,layer,x,bias)
    if MODE in {"baseline", "operator_profile", "layout_check"} or group not in STEMS:
        return native(self, layer, x, bias)
    if CAPTURE_M is None:
        return native(self, layer, x, bias)
    if bias is not None:
        raise RuntimeError("Qwen3 projection timing assumes no bias")
    if not hasattr(layer, "pa_retained_weight"):
        raise RuntimeError(f"missing unquantized GPU residual in {layer.prefix}")
    m = x.numel() // x.shape[-1]
    if m != CAPTURE_M:
        raise RuntimeError(f"batch shape {m} differs from capture descriptor {CAPTURE_M}")
    CAPTURED.add(f"{group}:M{m}")
    layout="direct" if MODE == "hybrid_direct" else "gather"
    if MODE.startswith("selective_") or MODE in {"compiled_selective","graph_selective"}:
        layout=POLICY.get((group,m),"native")
        if torch.cuda.is_current_stream_capturing():
            RECORDED_LAYOUTS.add(f"{group}:M{m}:{layout}")
        if layout == "native":
            return native(self, layer, x, bias)
    delay_ns = int(SERVICE[(group, m)]["side_service_ns"]) - TIMER_OFFSET_NS
    keep_zero_node=ARM in {"graph_selective_zero","compiled_selective_zero"}
    programmed=0 if keep_zero_node or MODE=="split_zero_wait" else max(1,delay_ns)
    if torch.cuda.is_current_stream_capturing():
        RECORDED_WAITS[f"{group}:M{m}"]=programmed
    return run_split(layer,x,layout,programmed,SIDE,STAMP,keep_zero_node=keep_zero_node)


def run_split(layer, x, layout, delay_ns, side, stamp,keep_zero_node=False):
    current = torch.cuda.current_stream()
    timed_branch=delay_ns>0 or keep_zero_node
    if timed_branch:
        side.wait_stream(current)
        with torch.cuda.stream(side):
            wait_ns(stamp, delay_ns)
    if layout == "direct":
        x2d = x.view(-1, x.shape[-1])
        out = layer.pa_destination[:x2d.shape[0]]
        for begin, offset, keep in layer.pa_physical_segments:
            weight = layer.pa_retained_weight[offset:offset + keep]
            torch.mm(x2d, weight.T, out=out[:, begin:begin + keep])
    else:
        retained = F.linear(x, layer.pa_retained_weight)
    if timed_branch:
        current.wait_stream(side)
    if layout == "direct":
        return out.view(*x.shape[:-1], out.shape[-1])
    return torch.index_select(retained, -1, layer.pa_return_map)


def _patch_graph_program():
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
    original=Qwen3ForCausalLM.forward

    @functools.wraps(original)
    def graph_program(model,*args,**kwargs):
        if CAPTURE_M is None:
            return original(model,*args,**kwargs)
        chosen=CAPTURE_M in ACTIVE_M
        if torch.cuda.is_current_stream_capturing():
            RECORDED_GRAPHS.add(f"M{CAPTURE_M}:"+("direct_rows" if chosen else "native_compiled"))
        if not chosen:
            return original(model,*args,**kwargs)
        ctx=get_forward_context()
        prior=ctx.skip_compiled
        ctx.skip_compiled=True
        try:
            return original(model,*args,**kwargs)
        finally:
            ctx.skip_compiled=prior

    Qwen3ForCausalLM.forward=graph_program


def register():
    global NATIVE_APPLY, SPARSE
    from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod
    cls = Fp8PerTensorOnlineLinearMethod
    if getattr(cls, "_pa_timing_installed", False):
        return
    if MODE not in {"baseline", "hybrid", "hybrid_calibrated", "hybrid_direct", "operator_profile", "split_zero_wait",
                    "selective_gather", "selective_direct", "selective_mixed", "layout_check",
                    "compiled_native", "compiled_selective","graph_selective"}:
        raise ValueError(MODE)
    _load_service()
    if ARM=="compiled_selective_sparse_down":
        raise ValueError("The experimental sparse-down arm is outside this release.")
    _patch_dispatch()
    prepare, apply = cls.process_weights_after_loading, cls.apply
    NATIVE_APPLY = apply
    if MODE=="graph_selective":
        _patch_graph_program()
    if MODE.startswith("compiled_"):
        @torch.library.custom_op("pa_hardware::project", mutates_args=(), device_types="cuda")
        def opaque_project(x:torch.Tensor, layer_name:str, width:int)->torch.Tensor:
            method, layer = NATIVE_LAYER[layer_name]
            return _execute(method, layer, x, None, NATIVE_APPLY, layer_name.rsplit(".",1)[-1])

        @opaque_project.register_fake
        def fake_project(x, layer_name, width):
            return x.new_empty((*x.shape[:-1],width))
    cls.process_weights_after_loading = lambda self, layer: _prepare(self, layer, prepare)
    cls.apply = lambda self, layer, x, bias=None: _apply(self, layer, x, bias, apply)
    cls._pa_timing_installed = True
    print(f"PHOTONAUDIT_REGISTER mode={MODE} pid={os.getpid()}", flush=True)
