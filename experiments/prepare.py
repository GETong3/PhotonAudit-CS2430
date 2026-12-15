"""Rebuild the six workload signatures from two public files, without vLLM or a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile

from audit.common import index, require, rows
from runtime.prefill.replay import get_agentx_chains, get_chains

BLOCK = 64
CONTEXT = 131072
CALLS = 48
SWE = "2f7cb044b4e45ef05b7d05337a6a947094fb3e44bc0ef0753d3566ffbab8591b"
AGENTX = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"


def check_file(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    require(digest.hexdigest() == expected, f"Unexpected SHA-256 for {path.name}")


def session(record):
    """Serialize subagents in start order and apply the context cut per stream."""
    require(record["block_size"] == BLOCK, "Unexpected block size")
    ordered = []
    for item in record["requests"]:
        if item.get("type") == "subagent":
            stream = "sub:" + str(item.get("agent_id", "?"))
            ordered.extend((stream, q) for q in item.get("requests") or [])
        else:
            ordered.append(("main", item))
    cut, calls = set(), []
    for stream, q in sorted(ordered, key=lambda pair: pair[1]["t"]):
        if q["in"] + q["out"] > CONTEXT:
            cut.add(stream)
        if stream not in cut and q["in"] > 0:
            calls.append((stream, q))
    return calls


def offsets(stream):
    """Keep file offsets rather than every prefix block of the 1.85 GB trace."""
    result = []
    while True:
        pos = stream.tell()
        line = stream.readline()
        if not line:
            break
        if line.strip() and session(json.loads(line)):
            result.append(pos)
    return result


def block_ids(calls, i):
    stream, q = calls[i]
    own = q["hash_ids"]
    full = q["in"] // BLOCK
    # Use the first same-stream continuation only if it extends the prompt.
    for j in range(i + 1, len(calls)):
        sid, nxt = calls[j]
        if sid != stream:
            continue
        ids = nxt["hash_ids"]
        if len(ids) >= full and ids[:full] == own[:full]:
            return ids[:(q["in"] + max(q["out"], 1) + BLOCK - 1) // BLOCK]
        break
    return own[:(q["in"] + BLOCK - 1) // BLOCK]


def salted(salt, block):
    message = f"{salt}:{block & ((1 << 63) - 1)}".encode()
    digest = hashlib.blake2b(message, digest_size=8).digest()
    return int.from_bytes(digest, "little") >> 1


def client_calls(stream, positions, rng, seed, client):
    chain = []
    for visit, pos in enumerate(rng.sample(positions, len(positions))):
        stream.seek(pos)
        calls = session(json.loads(stream.readline()))
        start = int(rng.uniform(.25, .75) * len(calls)) if visit == 0 else 0
        salt = f"{seed}:{client}:{visit}"
        for i in range(start, len(calls)):
            _, q = calls[i]
            gap = 0
            if i + 1 < len(calls):
                gap = calls[i + 1][1]["t"] - q["t"] - (q.get("api_time") or 0)
            chain.append(dict(input_toks=q["in"], output_toks=max(q["out"], 1),
                              tool_duration_ns=int(min(300, max(0, gap)) * 1e9),
                              block_tokens=BLOCK,
                              block_ids=[salted(salt, b) for b in block_ids(calls, i)]))
            if len(chain) == CALLS:
                return chain
    raise ValueError("Too few calls")


def prepare_agentx(path, folder):
    with path.open("rb") as stream:
        positions = offsets(stream)
        rng = random.Random(1)
        # All three grids start at seed 1. Generate their common prefix just once.
        clients = []
        for i in range(32):
            chain = client_calls(stream, positions, rng, 1, i)
            record = dict(session_id=f"client_{i}", arrival_time_ns=i * 500000000,
                          sub_requests=chain)
            clients.append(json.dumps(record) + "\n")
            if len(clients) in (1, 8, 32):
                name = f"agentx_c{len(clients)}_k48_s1.jsonl"
                (folder / name).write_bytes("".join(clients).encode("utf-8"))


def verify(name, path):
    """Check token identities and compare every request with the recorded windows."""
    jobs = index(rows("prefill/jobs"), "job", "C", "arm")
    events = index(rows("prefill/requests"), "run", "client", "ordinal")
    windows = index(rows("prefill/windows"), "job", "C", "arm")
    require(set(jobs) == set(windows), "Different replay windows")
    runs = {q["run"] for key, q in windows.items() if jobs[key]["workload"] == name}
    grids, count, seen = {}, 0, set()
    for window in windows.values():
        job = jobs[window["job"], window["C"], window["arm"]]
        if job["workload"] != name:
            continue
        c, k, seed = (int(job[key]) for key in ("C", "K", "seed"))
        ns = f"{name}:c{c}:k{k}:s{seed}"
        if ns not in grids:
            build = get_agentx_chains if name == "agentx" else get_chains
            chains = build(path, c, k, seed, ns)
            manifest, requests = [], []
            for i, chain in enumerate(chains):
                for j, (session_id, turn, ids, n, wait) in enumerate(chain):
                    token_hash = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                    manifest.append((i, session_id, turn, len(ids), n, round(wait, 6), token_hash))
                    requests.append((str(i), str(j), len(ids), n, round(wait * 1e6)))
            signature = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
            require(len(requests) == c * k, f"Short input for {ns}")
            grids[ns] = signature, requests
            del chains
        signature, requests = grids[ns]
        require(signature == window["trace"], f"Different token manifest for {ns}")
        for client, ordinal, prompt, output, delay in requests:
            key = (window["run"], client, ordinal)
            event = events[key]
            actual = tuple(int(event[a]) for a in ("prompt", "output", "delay_us"))
            require(actual == (prompt, output, delay), f"Request mismatch at {key}")
            seen.add(key)
        count += 1
    require(len(grids) == 3, "Expected three concurrency settings")
    require(count == len(runs), "Duplicate run")
    require(seen == {key for key in events if key[0] in runs}, "Unmatched request")
    for ns, (signature, _) in sorted(grids.items()):
        print(ns, signature)
    print(f"{name}: verified {count} windows and {len(seen):,} requests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swe", type=Path, required=True, help="Public SWE session JSONL")
    parser.add_argument("--agentx", type=Path, help="Public AgentX trace JSONL")
    parser.add_argument("--out", type=Path, help="New directory for the three AgentX inputs")
    args = parser.parse_args()
    if bool(args.agentx) != bool(args.out):
        parser.error("--agentx and --out go together")
    check_file(args.swe, SWE)
    verify("swe", args.swe)
    if args.agentx:
        require(not args.out.exists(), "Choose a new output directory")
        check_file(args.agentx, AGENTX)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            stage = Path(tmp) / "agentx"
            stage.mkdir()
            prepare_agentx(args.agentx, stage)
            verify("agentx", stage)
            stage.rename(args.out)


if __name__ == "__main__":
    main()
