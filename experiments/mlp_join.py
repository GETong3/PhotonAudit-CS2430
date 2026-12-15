"""Exercise a Qwen3-32B MLP on one CUDA GPU with local weights and an optional captured input."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime.prefill import tp_service

HIDDEN, INTERMEDIATE = 5120, 25600
CHUNK = 2048


def plan(share, link=450):
    if not 0 < share < 1 or link <= 0:
        raise ValueError("Choose a nonempty split and a positive one-way link rate")
    kept = tp_service.keep_rows(INTERMEDIATE, share)
    if not 0 < kept < INTERMEDIATE:
        raise ValueError("Channel alignment left an empty branch")
    p = tp_service.params("o15s", link_bw=link*1e9)
    delay = tp_service.mlp_block_s(p, CHUNK, HIDDEN, INTERMEDIATE-kept)
    return kept, round(delay*1e9)


def read_layer(torch, folder, layer):
    from safetensors import safe_open
    paths = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    expected = [(INTERMEDIATE, HIDDEN), (INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE)]
    weights = []
    for name, shape in zip(("gate", "up", "down"), expected):
        key = f"model.layers.{layer}.mlp.{name}_proj.weight"
        file = (folder / paths[key]).resolve()
        # HF snapshots can be symlinks to the local content store.
        with safe_open(file, framework="pt", device="cpu") as src:
            t = src.get_tensor(key)
        if t.dtype != torch.bfloat16 or tuple(t.shape) != shape:
            raise ValueError(f"Expected BF16 {shape} for {name}")
        print(f"  {name:<5}  {shape[0]:6,d} x {shape[1]:6,d}     {t.nbytes/2**20:5.1f} MiB")
        weights.append(t.to("cuda"))
    return weights


def activations(torch, captures, layer):
    if captures is None:
        g = torch.Generator().manual_seed(2430)
        print("Input: 96 seeded vectors")
        return torch.randn(96, HIDDEN, generator=g).bfloat16().cuda()
    import numpy as np
    values = []
    for name in ("gate", "up"):
        source = captures / f"L{layer:02d}_{name}_proj.npz"
        with np.load(source, allow_pickle=False) as f:
            words = f["h"]
        if words.dtype != np.uint16 or words.shape[-1] != HIDDEN:
            raise ValueError("Expected the uint16 words of a captured BF16 activation")
        values.append(torch.from_numpy(words.copy()).view(torch.bfloat16).reshape(-1, HIDDEN))
    if not torch.equal(values[0], values[1]):
        raise ValueError("Gate and up inputs differ")
    signature = hashlib.sha256(values[0].view(torch.uint8).numpy().tobytes()).hexdigest()
    print(f"Input: {len(values[0])} captured rows. Gate and up match. SHA-256 {signature[:12]}")
    return values[0].cuda()


def channels(weights, start, stop):
    gate, up, down = weights
    return gate[start:stop], up[start:stop], down[:, start:stop].contiguous()


def mlp(x, weights):
    from torch.nn.functional import linear, silu
    gate, up, down = weights
    values = silu(linear(x, gate)) * linear(x, up)
    return linear(values, down)


def rel_error(y, ref):
    return 100 * (y.float() - ref.float()).norm().item() / ref.float().norm().item()


def verify_sum(torch, x, weights):
    full = mlp(x, weights)
    print("Full BF16 MLP -> split by channel -> add BF16 partial sums")
    print(" Share    Kept    Other   Without other     Joined error")
    results = []
    for k in range(1, 20):
        keep, _ = plan(k/20)
        local = mlp(x, channels(weights, 0, keep))
        other = mlp(x, channels(weights, keep, INTERMEDIATE))
        missing = rel_error(local, full)
        error = rel_error(local + other, full)
        if not 0 <= error < 1.0 or not missing > error:
            raise RuntimeError("The channel split failed the local arithmetic check")
        print(f" {5*k:4d}%  {keep:6,d}  {INTERMEDIATE-keep:7,d}      {missing:8.3f}%         {error:7.4f}%")
        results.append(dict(kept=keep, missing_pct=missing, joined_pct=error))
    return results


def exercise(torch, x, weights, link):
    """Test the stream dependency and the actual join. Use a precomputed partial on the far side."""
    from runtime.prefill.device_wait import wait_ns
    keep, delay_ns = plan(0.20, link)
    local = channels(weights, 0, keep)
    remote = channels(weights, keep, INTERMEDIATE)
    batch = x.repeat((CHUNK + len(x) - 1)//len(x), 1)[:CHUNK]
    print(f"CUDA graph: repeat input rows to {len(batch):,}. Keep {keep:,} channels.")
    print("Both partials use this GPU. Compute the other partial before capture.")
    other = mlp(batch, remote)
    target = mlp(batch, local) + other
    if not torch.isfinite(target).all():
        raise RuntimeError("Invalid sum")

    main = torch.cuda.Stream()
    side = torch.cuda.Stream()
    main.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(main):
        fork, join = torch.cuda.Event(), torch.cuda.Event()
        stamp = torch.zeros(1, device="cuda", dtype=torch.int64)
        witness = torch.empty_like(stamp)

        def block():
            fork.record(main)
            with torch.cuda.stream(side):
                side.wait_event(fork)
                wait_ns(stamp, delay_ns)
                join.record(side)
            part = mlp(batch, local)
            main.wait_event(join)
            witness.copy_(stamp)
            return part.add_(other)

        for _ in range(3):
            block()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=main):
            joined = block()
        print(f"Modeled wait: {delay_ns/1000:.2f} us at {link:g} GB/s one way")
        for _ in range(8):
            stamp.zero_()
            graph.replay()
            if witness.item() < delay_ns or not torch.equal(joined, target):
                raise RuntimeError("Device wait or numerical join failed")
    main.synchronize()
    print("8/8 replays passed. Each wait reached its target. All joined values match.")
    return dict(link_GBs=link, delay_ns=delay_ns, replays=8, elements=target.numel())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Local BF16 Qwen3-32B folder")
    parser.add_argument("--captures", type=Path, help="Optional local directory with gate and up inputs")
    parser.add_argument("--layer", type=int, default=0, choices=range(64), metavar="N")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.checkpoint:
        if args.captures or args.out:
            parser.error("Supply --checkpoint for a CUDA run")
        print("Model only. Supply --checkpoint for a CUDA run.")
        for link in (450, 900):
            keep, ns = plan(.2, link)
            print(f"{link} GB/s, {keep:,} retained channels, {ns/1000:.2f} us external wait")
        return
    print(f"Qwen3-32B | layer {args.layer} | one BF16 feed-forward block")
    import torch
    with torch.no_grad():
        gpu = torch.cuda.get_device_name()
        print(f"{gpu} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
        w = read_layer(torch, args.checkpoint, args.layer)
        x = activations(torch, args.captures, args.layer)
        points = verify_sum(torch, x, w)
        checks = [exercise(torch, x, w, link) for link in (450, 900)]
    if args.out:
        result = dict(gpu=gpu, layer=args.layer, captured=args.captures is not None, rows=len(x),
                      error=points, stream_check=checks)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as fp:
            json.dump(result, fp, indent=2)
    print("Verified the arithmetic and the stream join. The wait comes from the device model.")


if __name__ == "__main__":
    main()
