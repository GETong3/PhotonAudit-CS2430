#!/usr/bin/env python3
"""Decode-path teacher forcing on agent contexts (swe_ctx.py) through a vLLM server.

--gen:   greedy continuation of every context: the model's own agent turn (up to --max-tokens), as token ids, plus
         its top-K logprobs in tf_logprobs.py format (*_tf.jsonl next to --out).
--score: the same contexts with the --targets turns forced token by token through real decode steps (pa_force logits
         processor, vllm_xargs pa_force; server flag --logits-processors pa_force:ForceTokens). vLLM returns raw
         logprobs (computed before logits processors), i.e. the model's own next-token distribution at every forced
         position. The context is an ordinary prefill, so with PA_NOISE_SCOPE=decode the noise plugin perturbs
         exactly the agent's own tokens, as in the decode-only placement; their KV entries carry the noise too.
Rows match tf_logprobs.py ({idx, first, ids, act, top_ids, top_lp}), so tf_compare.py applies unchanged.
Usage: python swe_tf.py (--gen | --score --targets T.jsonl) --base-url URL/v1 --model NAME --ctx CTX.jsonl
                        --out OUT.jsonl [--k 20] [--max-tokens 1024] [--threads 1] [--limit N]
"""
import argparse
import concurrent.futures as cf
import json
import os
import time

import httpx


def tid(s):
    return int(s.rsplit(":", 1)[1])                     # "token_id:123" (return_tokens_as_token_ids)


def tf_row(idx, first, ids, lp, k):
    act, top_ids, top_lp = [], [], []
    for x, d in zip(lp["token_logprobs"], lp["top_logprobs"]):
        act.append(round(x, 5))
        top = sorted(((v, tid(t)) for t, v in d.items()), key=lambda z: -z[0])[:k]
        top_ids.append([t for _, t in top])
        top_lp.append([round(v, 5) for v, _ in top])
    return {"idx": idx, "first": first, "ids": ids, "act": act, "top_ids": top_ids, "top_lp": top_lp}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--ctx", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gen", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--targets")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--longest", action="store_true", help="with --limit: take the longest contexts (memory checks)")
    a = p.parse_args()
    if a.gen == a.score or (a.score and not a.targets):
        raise SystemExit("need exactly one of --gen / --score (with --targets)")
    ctx = [json.loads(line) for line in open(a.ctx)]
    if a.longest:
        ctx.sort(key=lambda c: -c["n_ctx"])
    if a.limit:
        ctx = ctx[:a.limit]
    tg = {r["idx"]: r for r in map(json.loads, open(a.targets))} if a.score else {}
    if a.score:
        ctx = [c for c in ctx if c["idx"] in tg]
    client = httpx.Client(timeout=float(os.environ.get("PA_TF_TIMEOUT", "86400")))   # 11-18: the readout emulation queues requests for hours

    def post(body):
        for attempt in range(3):
            try:
                r = client.post(a.base_url.rstrip("/") + "/completions", json=body)
                r.raise_for_status()
                return r.json()["choices"][0]
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5)

    def one(c):
        body = {"model": a.model, "prompt": c["prompt_ids"], "temperature": 0, "logprobs": a.k,
                "return_tokens_as_token_ids": True}
        if a.gen:
            body["max_tokens"] = a.max_tokens
            ch = post(body)
            ids = [tid(t) for t in ch["logprobs"]["tokens"]]
            return ({"idx": c["idx"], "n_ctx": c["n_ctx"], "target": ids, "finish": ch["finish_reason"],
                     "text": ch["text"]}, tf_row(c["idx"], c["n_ctx"], ids, ch["logprobs"], a.k))
        target = tg[c["idx"]]["target"]
        body.update(max_tokens=len(target), vllm_xargs={"pa_force": target, "pa_force_plen": len(c["prompt_ids"])})
        ch = post(body)
        ids = [tid(t) for t in ch["logprobs"]["tokens"]]
        if ids != target:
            bad = next((i for i, (x, y) in enumerate(zip(ids, target)) if x != y), min(len(ids), len(target)))
            raise RuntimeError(f"forcing failed at idx {c['idx']}: position {bad}, got {ids[bad:bad + 3]}, "
                               f"want {target[bad:bad + 3]}, lengths {len(ids)}/{len(target)}")
        return None, tf_row(c["idx"], c["n_ctx"], ids, ch["logprobs"], a.k)

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.threads) as ex:
        res = sorted(ex.map(one, ctx), key=lambda r: r[1]["idx"])
    if a.gen:
        with open(a.out, "w") as f:
            for g, _ in res:
                f.write(json.dumps(g) + "\n")
    tf_out = a.out[:-len(".jsonl")] + "_tf.jsonl" if a.gen else a.out
    with open(tf_out, "w") as f:
        for _, r in res:
            f.write(json.dumps(r) + "\n")
    n = sum(len(r["act"]) for _, r in res)
    nll = -sum(sum(r["act"]) for _, r in res) / max(n, 1)
    extra = ""
    if a.gen:
        fin = [g["finish"] for g, _ in res]
        extra = f"; finish stop {fin.count('stop')}, length {fin.count('length')}"
    print(f"{'generated' if a.gen else 'forced'} {n} tokens in {len(res)} sequences ({time.time() - t0:.0f} s); "
          f"mean NLL {nll:.4f}{extra}")


if __name__ == "__main__":
    main()
