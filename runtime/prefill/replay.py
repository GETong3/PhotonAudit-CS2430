"""Closed-loop streaming requests with fixed token counts and preserved per-client tool delays."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import statistics
import struct
import threading
import time
import urllib.request
from pathlib import Path


def percentile(values, p):
    order = sorted(values)
    u = (len(order) - 1) * p
    i = int(u)
    return order[i] + (u - i) * (order[min(i + 1, len(order) - 1)] - order[i])


def get_chains(trace, clients, calls, seed, namespace, dry=False):
    with trace.open(encoding="utf-8") as stream:
        sessions = [json.loads(line)["sub_requests"] for line in stream if line.strip()]
    if not any(sessions):
        raise ValueError("Need at least one nonempty SWE session")
    rng = random.Random(seed)
    chains = []
    serial = 0
    for _ in range(clients):
        chain = []
        while len(chain) < calls:
            for si in rng.sample(range(len(sessions)), len(sessions)):
                serial += 1
                salt = int.from_bytes(hashlib.sha256(f"{namespace}:{serial}".encode()).digest()[:4], "little")
                prefix = [100 + ((salt >> (2*i)) % 29000) for i in range(8)]
                for turn, req in enumerate(sessions[si]):
                    original = req["input_tok_ids"]
                    target = int(req["input_toks"])
                    # LLMServingSim stores a prefix ID sequence and the billed token count separately.
                    # Preserve cacheable sequence structure and fill missing positions deterministically.
                    missing = max(0, target - len(original))
                    pad = [prefix[i % len(prefix)] for i in range(missing)]
                    ids = (pad + [256 + ((x + salt) % 139999) for x in original])[:target]
                    if ids:
                        ids[0] = 256 + salt % 139999
                    output = int(req["output_toks"])
                    wait = req.get("tool_duration_ns", 0) / 1e9
                    if dry:
                        ids = ids[:48]
                        output = 12
                        wait = 0
                    chain.append((si, turn, ids, output, wait))
                    if len(chain) >= calls:
                        break
                if chain:
                    si0,t,ids0,n,_ = chain[-1]
                    chain[-1] = (si0,t,ids0,n,0)
                if len(chain) >= calls:
                    break
        chains.append(chain)
    return chains


def get_agentx_chains(trace_dir, clients, calls, seed, namespace):
    source=trace_dir/f"agentx_c{clients}_k48_s{seed}.jsonl"
    blocks={}
    # The released trace exposes block identity and timing. Each unique block
    # gets deterministic legal token IDs so vLLM sees the same prefix reuse.
    def expand(block_id, size):
        key=(block_id,size)
        if key not in blocks:
            stable=hashlib.sha256(f"{namespace}:{block_id}".encode()).digest()
            rng=random.Random(int.from_bytes(stable[:8],"little"))
            blocks[key]=[rng.randrange(256,140000) for _ in range(size)]
        return blocks[key]
    chains=[]
    for i,line in enumerate(source.open()):
        trace=json.loads(line)
        chain=[]
        for step,r in enumerate(trace["sub_requests"][:calls]):
            target=int(r["input_toks"])
            ids=[t for bid in r["block_ids"] for t in expand(bid,r["block_tokens"])]
            if len(ids)<target:
                raise RuntimeError(f"AgentX missing blocks: client={i}, turn={step}, {len(ids)}<{target}")
            chain.append((i,step,ids[:target],int(r["output_toks"]),r.get("tool_duration_ns",0)/1e9))
        if len(chain)!=calls: raise RuntimeError("short AgentX trace")
        si,turn,ids,n,_=chain[-1]
        chain[-1]=(si,turn,ids,n,0.)
        chains.append(chain)
    if len(chains)!=clients: raise RuntimeError("incorrect number of AgentX client chains")
    return chains


def request(endpoint, ids, n, model, timeout_s=800, opener=urllib.request.urlopen):
    body = json.dumps({"model":model,"prompt":ids,"max_tokens":n,"temperature":0,
                       "ignore_eos":True,"stream":True,"return_token_ids":True,
                       "stream_options":{"include_usage":True}}).encode()
    req = urllib.request.Request(endpoint + "/v1/completions", data=body,
                                 headers={"Content-Type":"application/json"})
    start = time.monotonic()
    emission = []
    stream_tokens = 0
    token_digest = hashlib.sha256() if os.environ.get("PA_TOKEN_DIGEST")=="1" else None
    usage = None
    with opener(req, timeout=timeout_s) as response:
        for line in response:
            if not line.startswith(b"data: "): continue
            raw = line[6:].strip()
            if raw == b"[DONE]": break
            event = json.loads(raw)
            if "error" in event: raise RuntimeError(str(event["error"])[:350])
            if event.get("usage"): usage = event["usage"]
            for choice in event.get("choices", []):
                token_ids = choice.get("token_ids") or []
                if token_ids:
                    emission.append(time.monotonic())
                    stream_tokens += len(token_ids)
                    if token_digest is not None:
                        token_digest.update(struct.pack(f"<{len(token_ids)}I",*token_ids))
    end = time.monotonic()
    if (not emission or stream_tokens != n or not usage or usage["completion_tokens"] != n
            or usage["prompt_tokens"] != len(ids)):
        raise RuntimeError(f"unmatched response: {len(emission)} events, {stream_tokens} streamed tokens, "
                           f"{usage}, target={len(ids)}/{n}")
    ttft = emission[0] - start
    return dict(prompt=len(ids), tokens=n, start=start, end=end, ttft_ms=1000*ttft,
                output_token_sha256=token_digest.hexdigest() if token_digest is not None else None,
                tpot_ms=1000*(end-start-ttft)/max(1,n-1), emissions=len(emission),
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                stream_gaps_ms=[round((b-a)*1000,3) for a,b in zip(emission,emission[1:])])


def run(args, clients, calls, seed, name):
    namespace = f"{name}:c{clients}:k{calls}:s{seed}"
    if name == "agentx":
        chains = get_agentx_chains(args.agentx_dir,clients,calls,seed,namespace)
    else:
        chains = get_chains(args.trace, clients, calls, seed, namespace, args.dry)
    if name == "decode_power":
        # Short prompts exercise a 1,024-token decode tail at fixed concurrency.
        chains = [[(si,t,ids[:128],1024,0.) for si,t,ids,n,w in chain] for chain in chains]
    manifest = [(i,si,t,len(ids),n,round(w,6),hashlib.sha256(bytes(json.dumps(ids),"ascii")).hexdigest())
                for i,chain in enumerate(chains) for si,t,ids,n,w in chain]
    signature = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
    rows = []
    lock = threading.Lock()
    snapshots=name=="swe" and os.environ.get("PA_WINDOW_SNAPSHOTS")=="1" and os.environ.get("PA_TIMING_MODE") in {"graph_selective","compiled_selective"}
    if snapshots:
        from window_snapshot import read_worker
        before=read_worker(args.output)
    wall_start = time.time()
    t0 = time.monotonic()
    def client(i, chain):
        if name in {"swe","agentx"} and not args.dry: time.sleep(.5*i)
        for si,turn,ids,n,wait in chain:
            r=request(args.endpoint, ids,n,args.model,2700 if name=="agentx" else 800)
            r.update(client=i, source_session=si, turn=turn, tool_delay_s=wait)
            with lock: rows.append(r)
            if wait: time.sleep(wait)
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        futures = [pool.submit(client,i,chain) for i,chain in enumerate(chains)]
        for f in futures: f.result()
    duration = time.monotonic() - t0
    end_wall = time.time()
    if snapshots:
        after=read_worker(args.output)
        path=args.output/f"window_{name}_c{clients}_k{calls}_s{seed}.json"
        path.write_text(json.dumps(dict(before=before,after=after,workload_sha256=signature,
                                        start_epoch=wall_start,end_epoch=end_wall),separators=(",",":")))
    all_gaps = [v for r in rows for v in r["stream_gaps_ms"]]
    total = sum(r["tokens"] for r in rows)
    result=dict(name=name,C=clients,K=calls,seed=seed,dry=args.dry,trace_hash=signature,
                start_epoch=wall_start,start_monotonic=t0,end_epoch=end_wall,duration_s=duration,
                requests=len(rows),output_tokens=total,output_tps=total/duration,
                prompt_tokens=sum(r["prompt"] for r in rows),
                mean_ttft_ms=statistics.mean(r["ttft_ms"] for r in rows),
                mean_tpot_ms=statistics.mean(r["tpot_ms"] for r in rows),
                p99_stream_gap_ms=percentile(all_gaps,.99) if all_gaps else None,
                records=rows)
    out=args.output/f"{name}_c{clients}_k{calls}_s{seed}.json"
    out.write_text(json.dumps(result, separators=(",",":")))
    print(f"CELL {name} C={clients} K={calls} seed={seed} {total} tokens {total/duration:.2f} tok/s",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    p.add_argument("--model", default="qwen")
    p.add_argument("--trace",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--grid",required=True,help="comma-separated C:K:seed")
    p.add_argument("--dry",action="store_true")
    p.add_argument("--decode-power",action="store_true")
    p.add_argument("--agentx-dir",type=Path)
    a=p.parse_args()
    run(a,1,1,7,"warmup")
    for cell in a.grid.split(","):
        c,k,s=map(int,cell.split(":"))
        run(a,c,k,s,"agentx" if a.agentx_dir else "swe")
    if a.decode_power:
        for c in (1,8):
            run(a,c,4,918,"decode_power")


if __name__=="__main__":
    main()
