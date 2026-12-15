"""Single-warp virtual optical device. The physical time unit is nanoseconds."""
import torch
import triton
import triton.language as tl


@triton.jit
def _timer():
    return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", constraints="=l",
                                    args=[], dtype=tl.uint64, is_pure=False, pack=1)


@triton.jit
def _wait_kernel(stamp, target_ns):
    start = _timer()
    now = start
    while now - start < target_ns:
        now = _timer()
    tl.store(stamp, (now - start).to(tl.int64))


def wait_ns(stamp, ns):
    _wait_kernel[(1,)](stamp, int(ns), num_warps=1, enable_fp_fusion=False)
