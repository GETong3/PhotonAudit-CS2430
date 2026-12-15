#!/usr/bin/env python3
"""Qwen3 projection operands for the waveform calibration and the tile-aware error model (audit 2026-11-15).

Teacher-forces real chat (instruction + the GPU reference answer, non-thinking chat template) through the model in
BF16 (HF transformers, one sequence at a time) and hooks the input of every projection (q, k, v, o, gate, up, down)
of every layer. Only answer positions (decode-like tokens) are used. Two products:

1) Waveform operands in Tong's wire format (BF16 bits as uint16), one file per layer and projection:
   ops/L<ll>_<proj>.npz with h [contexts, 16, K] (16 consecutive answer tokens starting at answer offset --offset),
   w [16, K] (the first 16 output rows), g [contexts, 16, 16] (the GPU BF16 product), D [K] (the power-of-two
   diagonal of the projection's input group, see below). Context 1 is "train" in Tong's loader.
2) Tile-aware error statistics for every layer, projection and conditioning. The optics scales each token's
   16-input tile by its absmax s_x[t, b] and each output row's 16-weight tile by its absmax s_w[j, b]; an error of
   std sigma_n per tile product in those normalized units gives output error variance
       V[t, j] = sigma_n^2 * sum_b s_x[t, b]^2 * s_w[j, b]^2.
   Per token we record kappa_t = sqrt(sum_j V[t, j] / sum_j y[t, j]^2) / sigma_n: the token's relative output error
   per unit normalized noise. The current pa_noise proxy gives every token the same relative error (sigma x the
   token's segment RMS), so the spread of kappa across tokens, layers and projections is what that proxy misses.
   A histogram of the per-element ratio sqrt(V[t, j]) / RMS_t(y) / sigma_n is also kept (row heterogeneity).
   Conditionings: "none" (raw operands) and "d" (x / D, W * D with a power-of-two SmoothQuant diagonal, alpha 0.5,
   fitted on separate calibration answers; D is shared by the projections that read the same input: q/k/v and
   gate/up, so it can be folded into the preceding RMSNorm weight as in a deployment).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GROUP = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
         "gate_proj": "gu", "up_proj": "gu", "down_proj": "down"}
LEAD = {"qkv": "q_proj", "o": "o_proj", "gu": "gate_proj", "down": "down_proj"}   # one hook records each input
TILE = 16
BINS = np.linspace(-2.0, 4.0, 301)   # log10 of the per-element ratio


def bits(t):
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-calib", type=int, default=32)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--n-ops", type=int, default=6)
    ap.add_argument("--offset", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--layers", default="all")
    a = ap.parse_args()
    torch.set_grad_enabled(False)   # D and the weight scales come from parameters; nothing here needs autograd
    os.makedirs(os.path.join(a.out, "ops"), exist_ok=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                                 attn_implementation="sdpa").eval()
    print(f"model loaded in {time.time() - t0:.0f} s", flush=True)

    seqs = []
    for line in open(a.answers):
        r = json.loads(line)
        p = tok.apply_chat_template([{"role": "user", "content": r["instruction"]}], tokenize=True,
                                    add_generation_prompt=True, enable_thinking=False)
        if not isinstance(p, list):
            p = list(p["input_ids"])
        ans = tok(r["output"], add_special_tokens=False)["input_ids"]
        ids = (p + ans)[: a.max_len]
        if len(ids) - len(p) >= a.offset + TILE:
            seqs.append((r["idx"], ids, len(p)))
    calib, evals = seqs[: a.n_calib], seqs[a.n_calib: a.n_calib + a.n_eval]
    print(f"{len(seqs)} usable answers; calib {len(calib)}, eval {len(evals)}, operand contexts {a.n_ops}", flush=True)

    layers = model.model.layers
    sel = range(len(layers)) if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    mods = {}
    for i in sel:
        for p in PROJS:
            parent = layers[i].self_attn if p in ("q_proj", "k_proj", "v_proj", "o_proj") else layers[i].mlp
            mods[(i, p)] = getattr(parent, p)

    state = dict(mode="calib", lo=0, hi=0, ops=None)
    amax_x = {}                       # (layer, group) -> per-channel absmax over calibration answers
    D = {}                            # (layer, group) -> power-of-two diagonal
    sw2 = {}                          # (layer, proj, cond) -> per-row tile absmax squared [N, B]
    kap = {}                          # (layer, proj, cond) -> list of per-token kappa
    xmax = {}                         # (layer, group) -> list of per-token input absmax
    hist = {}                         # (layer, proj, cond) -> histogram counts
    ops = {}                          # (layer, proj) -> dict of operand arrays

    def hook_for(i, p):
        g = GROUP[p]

        def hook(module, args):
            x = args[0][0, state["lo"]:state["hi"]]            # answer positions [Ta, K], BF16
            if state["mode"] == "calib":
                if p == LEAD[g]:
                    m = x.abs().amax(0).float()
                    amax_x[(i, g)] = torch.maximum(amax_x[(i, g)], m) if (i, g) in amax_x else m
                return None
            W = module.weight                                    # [N, K] BF16
            ta, k = x.shape
            y = F.linear(x, W).float()
            den = y.pow(2).sum(1)                                # [Ta]
            rms = (den / W.shape[0]).sqrt()
            if p == LEAD[g]:
                xmax.setdefault((i, g), []).append(x.abs().amax(1).float().cpu().numpy())
            for cond in ("none", "d"):
                dv = D[(i, g)] if cond == "d" else None
                key = (i, p, cond)
                if key not in sw2:
                    wc = W.float() * dv[None, :] if dv is not None else W.float()
                    sw2[key] = wc.abs().view(W.shape[0], k // TILE, TILE).amax(-1).pow(2).contiguous()
                xc = x.float() / dv[None, :] if dv is not None else x.float()
                sx2 = xc.abs().view(ta, k // TILE, TILE).amax(-1).pow(2)
                v = sx2 @ sw2[key].T                             # [Ta, N]
                kap.setdefault(key, []).append((v.sum(1) / den).sqrt().cpu().numpy())
                ratio = (v.sqrt() / rms[:, None]).clamp_min(1e-30).log10().flatten()
                h = torch.histc(ratio, bins=len(BINS) - 1, min=float(BINS[0]), max=float(BINS[-1])).cpu().numpy()
                hist[key] = hist.get(key, 0) + h
            if state["ops"] is not None:
                c = state["ops"]
                x16 = x[a.offset: a.offset + TILE]
                o = ops.setdefault((i, p), dict(h=np.zeros((a.n_ops, TILE, k), np.uint16),
                                                g=np.zeros((a.n_ops, TILE, TILE), np.uint16),
                                                w=bits(W[:TILE])))
                o["h"][c] = bits(x16)
                o["g"][c] = bits(F.linear(x16, W[:TILE]))
            return None
        return hook

    handles = [m.register_forward_pre_hook(hook_for(i, p)) for (i, p), m in mods.items()]

    def run(items, mode, n_ops=0):
        state["mode"] = mode
        for n, (_, ids, plen) in enumerate(items):
            state["lo"], state["hi"] = plen, len(ids)
            state["ops"] = n if n < n_ops else None
            with torch.no_grad():
                model(torch.tensor([ids], device="cuda"))
            if (n + 1) % 8 == 0:
                print(f"{mode} {n + 1}/{len(items)} at {time.time() - t0:.0f} s", flush=True)

    run(calib, "calib")
    for i in sel:
        for g, lead in LEAD.items():
            if g == "qkv":
                wcol = torch.cat([mods[(i, q)].weight for q in ("q_proj", "k_proj", "v_proj")]).abs().amax(0).float()
            elif g == "gu":
                wcol = torch.cat([mods[(i, q)].weight for q in ("gate_proj", "up_proj")]).abs().amax(0).float()
            else:
                wcol = mods[(i, lead)].weight.abs().amax(0).float()
            ratio = amax_x[(i, g)].clamp_min(1e-6) / wcol.clamp_min(1e-6)
            D[(i, g)] = torch.exp2(torch.round(0.5 * torch.log2(ratio)))
    run(evals, "eval", a.n_ops)
    for h in handles:
        h.remove()

    for (i, p), o in ops.items():
        np.savez_compressed(os.path.join(a.out, "ops", f"L{i:02d}_{p}.npz"), h=o["h"], w=o["w"], g=o["g"],
                            D=D[(i, GROUP[p])].cpu().numpy().astype(np.float32))
    summary, arrays = [], {}
    for (i, p, cond), parts in sorted(kap.items()):
        kt = np.concatenate(parts)
        arrays[f"kappa_L{i:02d}_{p}_{cond}"] = kt.astype(np.float32)
        arrays[f"hist_L{i:02d}_{p}_{cond}"] = hist[(i, p, cond)].astype(np.float64)
        q = np.percentile(kt, [50, 90, 99, 100])
        summary.append(dict(layer=i, proj=p, cond=cond, tokens=int(kt.size),
                            kappa_rms=float(np.sqrt(np.mean(kt ** 2))), kappa_p50=float(q[0]),
                            kappa_p90=float(q[1]), kappa_p99=float(q[2]), kappa_max=float(q[3])))
    for (i, g), parts in xmax.items():
        arrays[f"xmax_L{i:02d}_{g}"] = np.concatenate(parts).astype(np.float32)
    for (i, g), d in D.items():
        arrays[f"D_L{i:02d}_{g}"] = d.cpu().numpy().astype(np.float32)
    arrays["bins"] = BINS
    np.savez_compressed(os.path.join(a.out, "stats.npz"), **arrays)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(dict(model=a.model, answers=a.answers, calib_idx=[s[0] for s in calib],
                       eval_idx=[s[0] for s in evals], offset=a.offset, rows=summary), f, indent=1)
    print(f"saved {len(ops)} operand files and {len(summary)} stat rows to {a.out} in {time.time() - t0:.0f} s")
    for r in summary:
        if r["cond"] == "none" and r["layer"] in (sel[0], sel[len(sel) // 2], sel[-1]):
            print(r)
    print("CAPTURE_DONE", flush=True)


if __name__ == "__main__":
    main()
