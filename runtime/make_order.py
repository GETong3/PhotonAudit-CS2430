"""Input-channel order per projection for the v3 tile model (PA_NOISE_ORDER, 12-04).

For each layer and fused projection (qkv, o, gu = gate_up, down) the channels are sorted by their RMS over the captured
prompt tokens (largest first), so that each k-wide tile holds channels of similar size; the sorted order is kept only
where it lowers sum_{t,j} sum_b s_x[t,b]^2 s_w[j,b]^2 (the tile noise variance) on the captured tokens and weight rows,
otherwise the natural order is written (sorting hurts o_proj in about half the layers, tile_absmax.py).
Captures: q3ops ops/L??_<proj>.npz (h: 96 tokens x input width, w: 16 weight rows, D: diagonal). q, k, v (and gate, up)
share their input, so one order per fused projection, scored on the union of their rows.
Usage: make_order.py OPS_DIR TILE OUT.npz [nodiag]
"""
import glob, os, sys
import numpy as np


def bf16(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def blockmax(x, k):
    pad = (-x.shape[-1]) % k
    if pad:
        x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)])
    return np.abs(x).reshape(*x.shape[:-1], -1, k).max(-1)


def tile_var(x, w, k):
    return float((blockmax(x, k)**2 @ (blockmax(w, k)**2).T).sum())


GROUPS = {"qkv": ("q_proj", "k_proj", "v_proj"), "o": ("o_proj",), "gu": ("gate_proj", "up_proj"), "down": ("down_proj",)}


def main(ops, k, out, diag=True):
    layers = sorted({int(os.path.basename(f)[1:3]) for f in glob.glob(os.path.join(ops, "L*_*.npz"))})
    res, stats = {"tile": np.int32(k)}, {g: [0, 0, 0.0, 0.0] for g in GROUPS}
    for L in layers:
        for g, members in GROUPS.items():
            zs = [np.load(os.path.join(ops, f"L{L:02d}_{m}.npz")) for m in members]
            D = zs[0]["D"] if diag else np.ones(zs[0]["h"].shape[-1], np.float32)
            x = bf16(zs[0]["h"]).reshape(-1, zs[0]["h"].shape[-1]) / D[None, :]
            w = np.concatenate([bf16(z["w"]) for z in zs]) * D[None, :]
            order = np.argsort(-np.sqrt((x**2).mean(0)), kind="stable")
            nat, srt = tile_var(x, w, k), tile_var(x[:, order], w[:, order], k)
            keep = srt < nat
            res[f"L{L:02d}_{g}"] = (order if keep else np.arange(x.shape[1])).astype(np.int32)
            st = stats[g]
            st[0] += keep; st[1] += 1; st[2] += min(nat, srt); st[3] += nat
    np.savez(out, **res)
    print(f"{out}: tile {k}, {len(layers)} layers, diagonal {'on' if diag else 'off'}")
    for g, (ns, n, best, nat) in stats.items():
        print(f"  {g:5s}: sorted in {ns}/{n} layers; tile variance (captured tokens) {best/nat:.2f} x natural order")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], diag=len(sys.argv) < 5)
