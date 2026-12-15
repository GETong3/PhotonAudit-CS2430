"""Balanced GPU share per projection group for the timed partial prefill (PhotonAudit, 12-09).

On the job's own GPU, time the GPU-share kernel of each Qwen3 projection group for GPU shares g = 0, 0.05, ..., 1 at
M = 128, 256, 512, 1024 and 2048 token rows: native FP8 W8A8 CUTLASS (vLLM's cutlass_scaled_mm with dynamic per-token
activation scales) on GPUs that support it, BF16 F.linear otherwise, plus the copy of the kept rows into the
full-width output, as in tp_plugin.py. Random weights and inputs of the right shapes; the time does not depend on
the values.

For each service file, the balanced share at M = 2048 is the g on the grid that minimizes
max(GPU time(g), engine service(1 - g)); per-M optima are reported too. Output: calib_gpu.tsv (measured GPU times),
split_<service>.json ({group: g}), calib_<service>.tsv.
Usage: python3 tp_calibrate.py --config <config.json> --out <dir> --service svc1.json [svc2.json ...]
                              [--size-rule] [--heads]

12-12 (plugins/pa_timed_prefill_g2; the outputs above are computed exactly as before):
  --size-rule  size_<service>.json and size_<service>_mlpblock.json for the size modes of tp_plugin.py. Per projection
               group (the MLP block in mlpblock), with g the balanced share of that file: for each call size n (token
               rows, 1..2048), the GPU time at g is interpolated linearly in M between the calibrated sizes (the M = 128
               value below 128), and the call goes to the engine alone when engine(every row, n) <= max(GPU(g, n),
               engine(rows the GPU does not keep, n)). The file lists those n as ranges ("engine_only").
  --heads      heads_<service>.json and calib_heads_<service>.tsv for the head modes: on this GPU, the time of the GPU's
               part of the attention block when it keeps j of the KV heads (j = 0..kvh): qkv_proj rows of those heads
               (plus the copy into the full-width output), FlashAttention for those heads (head-sliced query, paged KV
               cache and compact output, as tp_plugin.py runs it; causal; one sequence of M = 2048 new tokens after 0,
               4096 or 16384 earlier tokens) and o_proj's K-slice over those heads (plus the add of the engine's partial
               sum). The engine's part uses tp_service.py (head_qkv_parts, attn_parts, head_o_parts). The GPU keeps
               j* = argmin_j sum over the three calls of max(GPU, engine), at the reference point M = 2048 with no
               earlier tokens (the same point as the balanced share); the other prefixes are reported only.
"""
import argparse
import json
import statistics
from pathlib import Path

import torch
from torch.nn import functional as F

import tp_service

GRID = [round(0.05 * i, 2) for i in range(21)]
MS = (128, 256, 512, 1024, 2048)        # 2048 sets the balanced share; the rest serve tp_predict (short chunks)


def timer(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        out.append(a.elapsed_time(b) * 1e-3)
    return statistics.median(out)


def cutlass_ok():
    try:
        from vllm import _custom_ops as ops
        x = torch.randn(32, 256, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        qx, xs = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        ws = torch.ones(1, 1, device="cuda", dtype=torch.float32)
        ops.cutlass_scaled_mm(qx, w.t(), scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        return torch.cuda.get_device_capability()[0] >= 9
    except Exception as e:  # noqa: BLE001
        print("CUTLASS FP8 not usable here:", repr(e)[:200])
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--service", nargs="+", required=True)
    ap.add_argument("--size-rule", action="store_true")
    ap.add_argument("--heads", action="store_true")
    ap.add_argument("--maxm", type=int, default=2048)
    ap.add_argument("--heads-only", action="store_true", help="only the head calibration (implies --heads)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(a.config).read_text())
    shapes = tp_service.shapes(cfg)
    fp8 = cutlass_ok()
    if a.heads_only:
        heads(a, cfg, fp8, out)
        return
    if fp8:
        from vllm import _custom_ops as ops
    torch.manual_seed(5)
    gpu = {}
    rows = []
    for g, (k, widths) in shapes.items():
        n = sum(widths)
        for m in MS:
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            buf = torch.zeros(m, n, device="cuda", dtype=torch.bfloat16)
            for share in GRID:
                keeps = [tp_service.keep_rows(w, share) for w in widths]
                kt = sum(keeps)
                if kt == 0:
                    gpu[(g, m, share)] = 0.0
                    rows.append((g, m, share, 0, 0.0))
                    continue
                segs, b, off = [], 0, 0
                for w, kp in zip(widths, keeps):
                    segs.append((b, off, kp))
                    b += w
                    off += kp
                if fp8:
                    wq = (torch.randn(kt, k, device="cuda", dtype=torch.bfloat16) * 0.05).to(torch.float8_e4m3fn)
                    wkn = wq.t()
                    ws = torch.full((1, 1), 0.01, device="cuda", dtype=torch.float32)

                    def run(x=x, wkn=wkn, ws=ws, segs=segs, buf=buf):
                        qx, xs = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                        part = ops.cutlass_scaled_mm(qx, wkn, scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16)
                        for bb, oo, kp in segs:
                            if kp:
                                buf[:, bb:bb + kp].copy_(part[:, oo:oo + kp])
                else:
                    wb = torch.randn(kt, k, device="cuda", dtype=torch.bfloat16) * 0.05

                    def run(x=x, wb=wb, segs=segs, buf=buf):
                        part = F.linear(x, wb)
                        for bb, oo, kp in segs:
                            if kp:
                                buf[:, bb:bb + kp].copy_(part[:, oo:oo + kp])
                t = timer(run)
                gpu[(g, m, share)] = t
                rows.append((g, m, share, kt, t))
                if share == 1.0:                         # native: the whole projection, no copy
                    if fp8:
                        def nat(x=x, wkn=wkn, ws=ws):
                            qx, xs = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                            ops.cutlass_scaled_mm(qx, wkn, scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16)
                    else:
                        def nat(x=x, wb=wb):
                            F.linear(x, wb)
                    gpu[(g, m, "native")] = timer(nat)
                    rows.append((g, m, "native", kt, gpu[(g, m, "native")]))
            del x, buf
            torch.cuda.empty_cache()
    # mlpblock: the GPU keeps a share g of the intermediate channels and runs, for those channels only, the same
    # sequence as tp_plugin.py: gate/up (compact [gate | up] output), SiLU*up, down's K-slice, plus the engine's
    # partial sum. g = 1 without the add is the native MLP.
    h, (inter, _) = shapes["gate_up_proj"][0], shapes["gate_up_proj"][1]
    try:
        silu_mul = torch.ops._C.silu_and_mul
    except Exception:  # noqa: BLE001
        silu_mul = None

    def act(a_in):
        d = a_in.shape[-1] // 2
        a_out = torch.empty(a_in.shape[0], d, device="cuda", dtype=torch.bfloat16)
        if silu_mul is not None:
            silu_mul(a_out, a_in)
        else:
            torch.mul(F.silu(a_in[:, :d]), a_in[:, d:], out=a_out)
        return a_out

    xs_by_m = {m: torch.randn(m, h, device="cuda", dtype=torch.bfloat16) for m in MS}
    eng_by_m = {m: torch.zeros(m, h, device="cuda", dtype=torch.bfloat16) for m in MS}
    for share in GRID + ["native"]:
        ki = inter if share == "native" else tp_service.keep_rows(inter, share)
        if ki == 0:
            for m in MS:
                gpu[("mlpblock", m, share)] = 0.0
                rows.append(("mlpblock", m, share, 0, 0.0))
            continue
        add = share != "native"
        if fp8:
            wgu = (torch.randn(2 * ki, h, device="cuda", dtype=torch.bfloat16) * 0.05).to(torch.float8_e4m3fn).t()
            wdn = (torch.randn(h, ki, device="cuda", dtype=torch.bfloat16) * 0.05).to(torch.float8_e4m3fn).t()
            ws = torch.full((1, 1), 0.01, device="cuda", dtype=torch.float32)

            def seq(x, eng, wgu=wgu, wdn=wdn, ws=ws, add=add):
                qx, sx = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                gu = ops.cutlass_scaled_mm(qx, wgu, scale_a=sx, scale_b=ws, out_dtype=torch.bfloat16)
                qa, sa = ops.scaled_fp8_quant(act(gu), use_per_token_if_dynamic=True)
                part = ops.cutlass_scaled_mm(qa, wdn, scale_a=sa, scale_b=ws, out_dtype=torch.bfloat16)
                if add:
                    part.add_(eng)
        else:
            wgu = torch.randn(2 * ki, h, device="cuda", dtype=torch.bfloat16) * 0.05
            wdn = torch.randn(h, ki, device="cuda", dtype=torch.bfloat16) * 0.05

            def seq(x, eng, wgu=wgu, wdn=wdn, add=add):
                part = F.linear(act(F.linear(x, wgu)), wdn)
                if add:
                    part.add_(eng)
        for m in MS:
            t = timer(lambda: seq(xs_by_m[m], eng_by_m[m]))
            gpu[("mlpblock", m, share)] = t
            rows.append(("mlpblock", m, share, ki, t))
        del wgu, wdn
        torch.cuda.empty_cache()
    del xs_by_m, eng_by_m
    with (out / "calib_gpu.tsv").open("w") as f:
        f.write(f"# gpu={torch.cuda.get_device_name()} kernel={'fp8_cutlass' if fp8 else 'bf16'}\n")
        f.write("group\tM\tgpu_share\tgpu_rows\tgpu_us\n")
        for g, m, share, kt, t in rows:
            f.write(f"{g}\t{m}\t{share}\t{kt}\t{t * 1e6:.2f}\n")
    for sp in a.service:
        svc = json.loads(Path(sp).read_text())
        svc.pop("sha256", None)
        name = svc["name"]
        best = {}
        lines = ["group\tM\tbest_gpu_share\tgpu_us\tengine_us\tnative_us\tspeedup_vs_native"]
        for g, (k, widths) in shapes.items():
            for m in MS:
                def cost(share):
                    eng = [w - tp_service.keep_rows(w, share) for w in widths]
                    return max(gpu[(g, m, share)], tp_service.service_s(svc, m, k, eng))
                s = min(GRID, key=cost)
                eng = [w - tp_service.keep_rows(w, s) for w in widths]
                te = tp_service.service_s(svc, m, k, eng)
                nat = gpu[(g, m, "native")]
                lines.append(f"{g}\t{m}\t{s}\t{gpu[(g, m, s)] * 1e6:.2f}\t{te * 1e6:.2f}\t{nat * 1e6:.2f}\t"
                             f"{nat / max(cost(s), 1e-12):.3f}")
                if m == 2048:
                    best[g] = s
        hh, (ii, _) = shapes["gate_up_proj"][0], shapes["gate_up_proj"][1]
        blk = dict(best)
        for m in MS:
            def bcost(share):
                return max(gpu[("mlpblock", m, share)],
                           tp_service.mlp_block_s(svc, m, hh, ii - tp_service.keep_rows(ii, share)))
            sb = min(GRID, key=bcost)
            te = tp_service.mlp_block_s(svc, m, hh, ii - tp_service.keep_rows(ii, sb))
            nat = gpu[("mlpblock", m, "native")]
            lines.append(f"mlpblock\t{m}\t{sb}\t{gpu[('mlpblock', m, sb)] * 1e6:.2f}\t{te * 1e6:.2f}\t"
                         f"{nat * 1e6:.2f}\t{nat / max(bcost(sb), 1e-12):.3f}")
            if m == 2048:
                blk["gate_up_proj"] = blk["down_proj"] = sb
        (out / f"split_{name}.json").write_text(json.dumps(best, indent=1, sort_keys=True))
        (out / f"split_{name}_mlpblock.json").write_text(json.dumps(blk, indent=1, sort_keys=True))
        (out / f"calib_{name}.tsv").write_text("\n".join(lines) + "\n")
        print("balanced", name, best, "mlpblock", blk)
        if a.size_rule:
            for layout, split in (("rows", best), ("mlpblock", blk)):
                rule = size_rule(svc, shapes, gpu, split, layout, a.maxm)
                suffix = "_mlpblock" if layout == "mlpblock" else ""
                (out / f"size_{name}{suffix}.json").write_text(json.dumps(rule, indent=1, sort_keys=True))
                print("size rule", name, layout, {g: r["engine_only"] for g, r in rule["groups"].items()})
    if a.heads:
        heads(a, cfg, fp8, out)


def heads(a, cfg, fp8, out):
    times = head_gpu_times(cfg, fp8)
    for sp in a.service:
        svc = json.loads(Path(sp).read_text())
        svc.pop("sha256", None)
        rule, lines = head_rule(svc, cfg, times)
        (out / f"heads_{svc['name']}.json").write_text(json.dumps(rule, indent=1, sort_keys=True))
        (out / f"calib_heads_{svc['name']}.tsv").write_text("\n".join(lines) + "\n")
        print("heads", svc["name"], "gpu_kv_heads", rule["gpu_kv_heads"], "of", rule["kvh"],
              "by earlier tokens", rule["best_by_earlier_tokens"])


def _interp(points, n):
    """Linear interpolation in M of [(M, t), ...] (sorted); the end values outside the calibrated range."""
    if n <= points[0][0]:
        return points[0][1]
    if n >= points[-1][0]:
        return points[-1][1]
    for (m0, t0), (m1, t1) in zip(points, points[1:]):
        if m0 <= n <= m1:
            return t0 + (t1 - t0) * (n - m0) / (m1 - m0)
    raise AssertionError(n)


def size_rule(svc, shapes, gpu, split, layout, maxm):
    """Token counts n (1..maxm) for which a call goes to the engine alone (see the module docstring)."""
    groups = {}
    keys = ["qkv_proj", "o_proj"] + (["mlpblock"] if layout == "mlpblock" else ["gate_up_proj", "down_proj"])
    for key in keys:
        if key == "mlpblock":
            h, (inter, _) = shapes["gate_up_proj"][0], shapes["gate_up_proj"][1]
            share = split["gate_up_proj"]
            eng_split = lambda n, s=share: tp_service.mlp_block_s(svc, n, h, inter - tp_service.keep_rows(inter, s))
            eng_all = lambda n: tp_service.mlp_block_s(svc, n, h, inter)
        else:
            k, widths = shapes[key]
            share = split[key]
            eng = [w - tp_service.keep_rows(w, share) for w in widths]
            eng_split = lambda n, k=k, eng=eng: tp_service.service_s(svc, n, k, eng)
            eng_all = lambda n, k=k, widths=widths: tp_service.service_s(svc, n, k, list(widths))
        pts = [(m, gpu[(key, m, share)]) for m in MS]
        ranges, lo = [], None
        for n in range(1, maxm + 1):
            only = eng_all(n) <= max(_interp(pts, n), eng_split(n))
            if only and lo is None:
                lo = n
            if not only and lo is not None:
                ranges.append([lo, n - 1])
                lo = None
        if lo is not None:
            ranges.append([lo, maxm])
        groups[key] = dict(share=share, engine_only=ranges,
                           calibrated=[dict(M=m, gpu_us=round(t * 1e6, 3),
                                            split_us=round(max(t, eng_split(m)) * 1e6, 3),
                                            engine_only_us=round(eng_all(m) * 1e6, 3)) for m, t in pts])
    return dict(service=svc["name"], layout=layout, maxm=maxm, groups=groups,
                rule="engine alone if engine(every row, n) <= max(GPU(g, n), engine(rows not kept, n)); GPU(g, n) "
                     "interpolated linearly in M between the calibrated sizes, the M = 128 value below 128")


def head_gpu_times(cfg, fp8, m=2048, pres=(0, 4096, 16384)):
    """GPU seconds of the head-split pieces for j = 0..kvh GPU KV heads (see the module docstring)."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    if fp8:
        from vllm import _custom_ops as ops
    kvh, g, hd, h = tp_service.head_dims(cfg)
    k_qkv, widths = tp_service.shapes(cfg)["qkv_proj"]
    try:
        from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
        ver = get_flash_attn_version()
    except Exception as e:  # noqa: BLE001
        print("FA version lookup failed:", repr(e)[:200])
        ver = None
    if ver is None:
        ver = 3 if torch.cuda.get_device_capability()[0] == 9 else 2
    res = {"fa_version": ver}
    torch.manual_seed(11)
    x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    buf = torch.zeros(m, sum(widths), device="cuda", dtype=torch.bfloat16)
    eng = torch.zeros(m, h, device="cuda", dtype=torch.bfloat16)
    ws = torch.full((1, 1), 0.01, device="cuda", dtype=torch.float32)
    for j in range(kvh + 1):
        keeps = [w * j // kvh for w in widths]
        kt = sum(keeps)
        if kt == 0:
            res[("qkv", j)] = 0.0
        else:
            segs, b, off = [], 0, 0
            for w, kp in zip(widths, keeps):
                segs.append((b, off, kp))
                b += w
                off += kp
            native = j == kvh                       # every head on the GPU: the stock projection, no copy
            if fp8:
                wkn = (torch.randn(kt, h, device="cuda", dtype=torch.bfloat16) * 0.05).to(torch.float8_e4m3fn).t()

                def run(wkn=wkn, segs=segs, native=native):
                    qx, xs = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                    part = ops.cutlass_scaled_mm(qx, wkn, scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16)
                    if not native:
                        buf[:, :part.shape[1]].copy_(part)
            else:
                wb = torch.randn(kt, h, device="cuda", dtype=torch.bfloat16) * 0.05

                def run(wb=wb, native=native):
                    part = F.linear(x, wb)
                    if not native:
                        buf[:, :part.shape[1]].copy_(part)
            res[("qkv", j)] = timer(run)
        kk = j * g * hd
        if kk == 0:
            res[("o", j)] = 0.0
        else:
            xo = torch.randn(m, kk, device="cuda", dtype=torch.bfloat16)
            native = j == kvh
            if fp8:
                wo = (torch.randn(h, kk, device="cuda", dtype=torch.bfloat16) * 0.05).to(torch.float8_e4m3fn).t()

                def run(xo=xo, wo=wo, native=native):
                    qx, xs = ops.scaled_fp8_quant(xo, use_per_token_if_dynamic=True)
                    part = ops.cutlass_scaled_mm(qx, wo, scale_a=xs, scale_b=ws, out_dtype=torch.bfloat16)
                    if not native:
                        part.add_(eng)
            else:
                wo = torch.randn(h, kk, device="cuda", dtype=torch.bfloat16) * 0.05

                def run(xo=xo, wo=wo, native=native):
                    part = F.linear(xo, wo)
                    if not native:
                        part.add_(eng)
            res[("o", j)] = timer(run)
        torch.cuda.empty_cache()
    bs = 16
    qfull = torch.randn(m, kvh * g, hd, device="cuda", dtype=torch.bfloat16)
    ofull = torch.empty(m, kvh * g, hd, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, m], device="cuda", dtype=torch.int32)
    for pre in pres:
        L = pre + m
        nb = -(-L // bs)
        phys = torch.randn(nb, bs, kvh, 2 * hd, device="cuda", dtype=torch.bfloat16) * 0.1   # NHD storage
        kv = phys.permute(0, 2, 1, 3)              # (blocks, KV heads, block size, 2 hd), as the backend sees it
        bt = torch.arange(nb, device="cuda", dtype=torch.int32).view(1, nb)
        su = torch.tensor([L], device="cuda", dtype=torch.int32)
        res[("attn", 0, pre)] = 0.0
        for j in range(1, kvh + 1):
            kc, vc = kv[:, :j].transpose(1, 2).split(hd, dim=-1)
            q = qfull[:, :j * g]
            o = ofull.view(-1)[:m * j * g * hd].view(m, j * g, hd)

            def run(q=q, kc=kc, vc=vc, o=o, L=L, bt=bt, su=su):
                flash_attn_varlen_func(q=q, k=kc, v=vc, max_seqlen_q=m, cu_seqlens_q=cu, max_seqlen_k=L,
                                       seqused_k=su, softmax_scale=hd ** -0.5, causal=True, block_table=bt, out=o,
                                       fa_version=ver)
            res[("attn", j, pre)] = timer(run)
        del phys, kv
        torch.cuda.empty_cache()
    res["m"], res["pres"] = m, pres
    return res


def head_rule(svc, cfg, times):
    kvh, g, hd, h = tp_service.head_dims(cfg)
    m, pres = times["m"], times["pres"]
    lines = ["earlier_tokens\tgpu_kv_heads\tgpu_qkv_us\tgpu_attn_us\tgpu_o_us\teng_qkv_us\teng_attn_us\teng_o_us\t"
             "block_us\tgpu_only_block_us\tchosen"]
    best = {}
    for pre in pres:
        tot = {}
        rows = {}
        for j in range(kvh + 1):
            kv_e = kvh - j
            eq = tp_service.head_qkv_parts(svc, m, h, kv_e, g, hd)[0]
            ea = tp_service.attn_parts(svc, [(m, pre)], kv_e, g, hd)[0]
            eo = tp_service.head_o_parts(svc, m, h, kv_e, g, hd)[0]
            gq, ga, go = times[("qkv", j)], times[("attn", j, pre)], times[("o", j)]
            tot[j] = max(gq, eq) + max(ga, ea) + max(go, eo)
            rows[j] = (gq, ga, go, eq, ea, eo)
        jb = min(range(kvh + 1), key=lambda j: (tot[j], -j))
        best[pre] = jb
        native = tot[kvh]
        for j in range(kvh + 1):
            vals = "\t".join(f"{v * 1e6:.2f}" for v in rows[j])
            lines.append(f"{pre}\t{j}\t{vals}\t{tot[j] * 1e6:.2f}\t{native * 1e6:.2f}\t{'*' if j == jb else ''}")
    rule = dict(service=svc["name"], gpu_kv_heads=best[0], kvh=kvh, g=g, head_dim=hd, M=m, earlier_tokens=0,
                best_by_earlier_tokens={str(k): v for k, v in best.items()}, fa_version=times["fa_version"],
                rule="j* = argmin_j sum over qkv, attention and o of max(GPU(j), engine(kvh - j)) at M = 2048 new "
                     "tokens with no earlier tokens (ties: more GPU heads)")
    return rule, lines


if __name__ == "__main__":
    main()
