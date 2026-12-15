"""Measure real loaded model projections with independent even/odd layer traversals."""
import csv
import math
import os
import random
import re
from pathlib import Path

import torch


def profile_model(groups, service, offset_ns, side, stamp):
    from pa_timing import run_split
    tiny = os.environ.get("PA_TINY") == "1"
    if len(groups) != 4:
        raise RuntimeError("Cannot profile until all four projection groups have loaded")
    generator = torch.Generator(device="cuda").manual_seed(239)
    order = random.Random(239)
    path = Path(os.environ["PA_RESULT_DIR"]) / "operators.csv"
    fields = ("model", "group", "captured_M", "layer_bin", "layer_ids", "block",
              "mode", "elapsed_us", "n_layers", "retained_weight_mib", "side_service_ns",
              "timer_offset_ns", "native_kernel")
    with path.open("w", newline="") as output, torch.inference_mode():
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for group, entries in sorted(groups.items()):
            layer_id = lambda e: int(re.search(r"\.layers\.(\d+)\.", e[1].prefix).group(1))
            ordered = sorted(entries, key=layer_id)
            bytes_per_layer = ordered[0][1].pa_retained_weight.numel() * 2
            wanted = max(4, math.ceil(128 * (2**20) / bytes_per_layer))
            for parity in (0, 1):
                subset = [e for e in ordered if layer_id(e) % 2 == parity][:wanted]
                if not subset or (not tiny and len(subset) * bytes_per_layer < 96 * 2**20):
                    raise RuntimeError("Independent layer subset is too small to escape the H200 L2")
                weight = subset[0][1].pa_retained_weight
                for m in ((1, 2) if tiny else range(1, 33)):
                    x = torch.randn((m, weight.shape[1]), device=weight.device,
                                    dtype=weight.dtype, generator=generator)
                    ns = int(service[(group, m)]["side_service_ns"])
                    def traverse(mode):
                        for method, layer, native in subset:
                            if mode == "native_fp8":
                                native(method, layer, x, None)
                            else:
                                run_split(layer, x, mode.removeprefix("parallel_"),
                                          max(1, ns-offset_ns), side, stamp)
                    graphs = {}
                    for mode in ("native_fp8", "parallel_gather", "parallel_direct"):
                        traverse(mode)
                        torch.cuda.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            traverse(mode)
                        graphs[mode] = graph
                        graph.replay()
                        torch.cuda.synchronize()
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    for block in range(3 if tiny else 11):
                        modes = list(graphs)
                        order.shuffle(modes)
                        for mode in modes:
                            events[0].record()
                            for _ in range(4):
                                graphs[mode].replay()
                            events[1].record()
                            events[1].synchronize()
                            us = events[0].elapsed_time(events[1])*1000/(4*len(subset))
                            writer.writerow(dict(model=os.environ["PA_MODEL_KEY"], group=group, captured_M=m,
                                layer_bin="even" if parity == 0 else "odd", layer_ids="|".join(str(layer_id(e)) for e in subset),
                                block=block, mode=mode, elapsed_us=us, n_layers=len(subset),
                                retained_weight_mib=bytes_per_layer*len(subset)/(2**20),
                                side_service_ns=ns, timer_offset_ns=offset_ns, native_kernel=type(subset[0][0].fp8_linear).__name__))
                    output.flush()
                    del graphs, graph
    print(f"PHOTONAUDIT_OPERATOR_PROFILE {path}", flush=True)
