"""Check the emulator clock, stream dependency, and interference with BF16 GEMM.

Added for the
prefill experiment: prefill-sized GEMMs (512 and 2048 token rows, 5120 x 7680) against 50-800 us waits, so the
interference check covers the wait lengths a prefill call programs."""
import argparse
import json
import statistics

import torch
from device_wait import wait_ns


def benchmark(fn, n):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(n):
            fn()
    samples = []
    for _ in range(9):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(1000 * begin.elapsed_time(end) / n)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--device",type=int,default=0)
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    torch.manual_seed(29)
    side = torch.cuda.Stream()
    stamp = torch.zeros(1, dtype=torch.int64, device="cuda")
    rows = []
    cases = [(m, 4096, 2048, (3., 10., 25., 60.)) for m in (1, 8, 32)]
    cases += [(m, 5120, 7680, (50., 200., 800.)) for m in (512, 2048)]
    for m, kdim, ndim, targets in cases:
        x = torch.randn(m, kdim, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(ndim, kdim, dtype=x.dtype, device=x.device)
        out = torch.empty(m, ndim, dtype=x.dtype, device=x.device)
        def gemm():
            torch.mm(x, w.T, out=out)
        for target in targets:
            def timer():
                wait_ns(stamp, target * 1000)
            def parallel():
                current = torch.cuda.current_stream()
                side.wait_stream(current)
                with torch.cuda.stream(side):
                    timer()
                gemm()
                current.wait_stream(side)
            def serial():
                timer()
                gemm()
            reps = 32 if m <= 32 else 8
            gpu = benchmark(gemm, reps)
            optical = benchmark(timer, reps)
            overlap = benchmark(parallel, reps)
            serial_us = benchmark(serial, reps)
            device_ns = int(stamp.item())
            if device_ns < target * 1000:
                raise RuntimeError(f"wait returned early: {device_ns}, target {target} us")
            rows.append(dict(tokens=m, k=kdim, n=ndim, target_us=target, device_ns=device_ns,
                             gemm_us=gpu, timer_us=optical, parallel_us=overlap,
                             serial_us=serial_us, ideal_parallel_us=max(gpu, optical)))
    latency_ns=round(1000*statistics.median(r["timer_us"]-r["target_us"] for r in rows if r["tokens"]<=32))
    validation=[]
    for target in (4.,9.,17.,41.,109.,230.):
        programmed=max(1,round(1000*target)-latency_ns)
        elapsed=benchmark(lambda:wait_ns(stamp,programmed),32)
        validation.append(dict(target_us=target,programmed_ns=programmed,graph_us=elapsed,
                               error_us=elapsed-target))
    zero_node_us=benchmark(lambda:wait_ns(stamp,0),32)
    zero_spin_ns=int(stamp.item())
    if zero_spin_ns!=0 or zero_node_us<=0:
        raise RuntimeError("The zero-service marker must execute without any programmed busy wait")
    with open(args.output, "w") as f:
        json.dump(dict(gpu=torch.cuda.get_device_name(), gpu_ordinal=args.device, torch=torch.__version__,
                       timing="median of nine graph replays; 32 groups per replay", rows=rows,
                       timer_node_offset_ns=latency_ns, validation=validation,
                       zero_service_node_us=zero_node_us,zero_service_spin_ns=zero_spin_ns),
                  f, indent=2)


if __name__ == "__main__":
    main()
