#!/usr/bin/env python3
"""Agent action agreement for paired runs: parse the tool call of every generated agent turn (swe_tf.py --gen output,
Qwen <tool_call> JSON) and compare it with the BF16 generation on the same context.

Per configuration, the share of contexts whose generated turn has, compared with the BF16 reference turn:
  same_action   the same tool calls (tool name and arguments; JSON key order ignored), or both no tool call;
  same_tool     the same tool names;
  same_head     the same first word of every bash command (grep, sed, python, ...).
95% intervals come from a session-clustered bootstrap: contexts of the same SWE session are resampled together. With
--floor NAME (a BF16 rerun) each configuration also gets the paired difference against the floor, same resamples.
Usage: python3 -I swe_action_compare.py --ref REF.jsonl --ctx CTX.jsonl --run NAME=PATH [...] [--floor NAME] [--csv OUT]
"""
import argparse
import csv
import json
import random
import re
import shlex

CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def actions(text):
    """Tuple of (tool name, normalized arguments, first word of the bash command) per tool call; () if none."""
    out = []
    for raw in CALL.findall(text or ""):
        try:
            j = json.loads(raw)
            name, args = j.get("name", "?"), j.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            norm = json.dumps(args, sort_keys=True)
            cmd = args.get("command", "") if isinstance(args, dict) else ""
        except (ValueError, AttributeError):
            name, norm, cmd = "UNPARSED", raw.strip(), ""
        try:
            words = shlex.split(cmd) if isinstance(cmd, str) else []
            head = words[0] if words else ""
        except ValueError:
            head = cmd.split()[0] if cmd.split() else ""
        out.append((name, norm, head))
    return tuple(out)


def load(path, field="text"):
    """Reject incomplete or duplicate records before forming any pairs."""
    result = {}
    with open(path, encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            idx = row["idx"]
            if idx in result:
                raise ValueError(f"Duplicate index {idx} in {path}")
            value = row.get(field)
            if field == "text" and isinstance(value, str):
                result[idx] = actions(value)
            elif field == "session" and isinstance(value, (str, int)) and str(value).strip():
                result[idx] = value
            else:
                raise ValueError(f"Missing or invalid {field} for {idx} in {path}")
    if not result:
        raise ValueError(f"No rows in {path}")
    return result


def check_pairs(ref, sess, runs):
    if ref.keys() != sess.keys():
        raise ValueError("Context and reference indices differ")
    for name, run in runs.items():
        if run.keys() != ref.keys():
            raise ValueError(f"Unpaired indices for {name}")
    return sorted(ref)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--ctx", required=True)
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--floor")
    p.add_argument("--csv")
    p.add_argument("--reps", type=int, default=2000)
    a = p.parse_args()
    ref = load(a.ref)
    sess = load(a.ctx, "session")
    if a.reps < 40:
        p.error("Use at least 40 resamples for the percentile interval.")
    runs = {}
    for spec in a.run:
        name, path = spec.split("=", 1)
        if not name or name in runs:
            p.error("Provide a unique name for each run.")
        runs[name] = load(path)
    if a.floor and a.floor not in runs:
        p.error("The selected floor must be a named run.")
    keys = check_pairs(ref, sess, runs)
    n_tool = sum(1 for k in keys if ref[k])
    print(f"{len(keys)} contexts in all runs; BF16 reference makes a tool call in {n_tool} ({n_tool / len(keys):.1%})")
    metrics = {"same_action": lambda r, g: r == g,
               "same_tool": lambda r, g: [x[0] for x in r] == [x[0] for x in g],
               "same_head": lambda r, g: [x[0] for x in r] == [x[0] for x in g] and [x[2] for x in r] == [x[2] for x in g]}
    hit = {(n, m): {k: float(f(ref[k], runs[n][k])) for k in keys} for n in runs for m, f in metrics.items()}
    groups = {}
    for k in keys:
        groups.setdefault(sess[k], []).append(k)
    glist = list(groups.values())
    rng = random.Random(0)
    boots = []
    for _ in range(a.reps):
        sample = [k for g in (rng.choice(glist) for _ in glist) for k in g]
        boots.append(sample)
    rows = []
    print(f"bootstrap: {a.reps} resamples of {len(glist)} sessions")
    for n in runs:
        cells = []
        for m in metrics:
            h = hit[(n, m)]
            est = sum(h[k] for k in keys) / len(keys)
            dist = sorted(sum(h[k] for k in s) / len(s) for s in boots)
            lo, hi = dist[int(0.025 * a.reps)], dist[int(0.975 * a.reps) - 1]
            row = dict(run=n, metric=m, share=round(est, 4), lo=round(lo, 4), hi=round(hi, 4))
            if a.floor and n != a.floor:
                fh = hit[(a.floor, m)]
                d0 = est - sum(fh[k] for k in keys) / len(keys)
                dd = sorted(sum(h[k] - fh[k] for k in s) / len(s) for s in boots)
                row.update(diff_vs_floor=round(d0, 4), diff_lo=round(dd[int(0.025 * a.reps)], 4),
                           diff_hi=round(dd[int(0.975 * a.reps) - 1], 4))
            rows.append(row)
            extra = f" (vs floor {row['diff_vs_floor']:+.3f} [{row['diff_lo']:+.3f}, {row['diff_hi']:+.3f}])" if "diff_vs_floor" in row else ""
            cells.append(f"{m} {est:.3f} [{lo:.3f}, {hi:.3f}]{extra}")
        print(f"{n:22s} " + " | ".join(cells))
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["run", "metric", "share", "lo", "hi", "diff_vs_floor", "diff_lo",
                                               "diff_hi"], restval="")
            w.writeheader()
            w.writerows(rows)
        print("wrote", a.csv)
    print("ACTION_DONE")


if __name__ == "__main__":
    main()
