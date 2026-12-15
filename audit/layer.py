"""Isolated decoder-layer projection. These times exclude serving and off-chip GPU joins."""
import json
from pathlib import Path

from runtime import pa_engine

from .common import DATA, rows, close
from .prefill import DIMS


def estimate(model, q, k, clients, baud=15.3, electronic=None):
    h, width, heads, _ = DIMS[model]
    cfg = dict(hidden_size=h, intermediate_size=width, num_attention_heads=heads,
               head_dim=128, num_key_value_heads=8)
    decode = q == 1
    name = electronic or ("FDc153C" if decode else "Fc153")
    spec = json.loads((DATA / "systems" / (name + ".json")).read_text(encoding="utf-8"))
    if not electronic:
        spec["matmul"]["baud"] = baud * 1e9
    spec = pa_engine.parse_spec(spec)
    terms = pa_engine.layer_terms(spec, pa_engine.model_dims(cfg), [(q, k)] * clients, decode=decode)
    bottleneck = max(("mm", "logic", "store"), key=terms.get)
    return dict(binding=bottleneck, **{k + "_us": 1e6 * terms[k] for k in
                ("layer", "mm", "logic", "store", "lin", "attn", "overhead")})


def study():
    out = []
    for gpu in rows("systems/gpu_layers"):
        h200 = float(gpu["layer_us"])
        close(sum(float(gpu[k]) for k in ("projections_us", "attention_us", "other_us")), h200, 0.151)
        for rate in (13.0, 15.3, 39.6, 170.0):
            result = estimate(gpu["model"], int(gpu["new_per_request"]),
                              int(gpu["prior_tokens"]), int(gpu["C"]), rate)
            out.append(dict(model=gpu["model"], phase=gpu["phase"], C=int(gpu["C"]), baud=rate,
                            h200_us=h200, **result, ratio=h200/result["layer_us"]))
    return dict(cases=out)


def report(result):
    print("Isolated layer | sum of H200 profiles vs. engine model | no GPU link")
    print("Model   Phase     C    GBd     H200 us  Engine us    Ratio   Limit")
    for row in result["cases"]:
        if row["phase"] == "prefill" or row["baud"] == 15.3:
            print(f"{row['model']:>4}    {row['phase']:7s}  {row['C']:2}  {row['baud']:>5.1f}   "
                  f"{row['h200_us']:8.1f} {row['layer_us']:9.1f}  {row['ratio']:6.2f}x   {row['binding']}")
    print("Prefill: 2,048 new tokens after 65,536. Decode: C=1 at 65,536 or C=64 at 4,096.")
