"""Separate distribution drift, paired action agreement and answer-level tests."""
from .common import close, index, require, rows

MARGIN_PP = -3.0
LABELS = {"rtp170": "Prefill proxy", "d2": "+ decode projections",
          "d1": "+ decode attention", "fp8all": "FP8 both phases"}


def actions(records, model):
    """Evaluate the registered endpoint using the saved paired session bootstrap."""
    lookup = index(records, "metric", "run")
    base = float(lookup["same_action", "pf8only"]["share"])
    entries = []
    for name, label in LABELS.items():
        row = lookup["same_action", name]
        estimate = float(row["share"])
        difference = 100 * (estimate - base)
        low, high = 100 * float(row["diff_lo"]), 100 * float(row["diff_hi"])
        close(difference, 100 * float(row["diff_vs_floor"]))
        require(low <= difference <= high, f"Inverted interval in {model}, {name}")
        entries.append(dict(model=model, run=name, arm=label, base=base, agreement=estimate,
                            diff_pp=difference, lo_pp=low, hi_pp=high, clears_margin=low > MARGIN_PP))
    return entries


def ifeval(records):
    out = []
    for row in records:
        diff = int(row["passes"]) - int(row["reference_passes"])
        if row["gains"] and row["losses"]:
            require(int(row["gains"]) - int(row["losses"]) == diff, "IFEval pairing mismatch")
        out.append(dict(**row, difference_pp=100 * diff / int(row["n"])))
    return out


def chat(records):
    """The 32B FP8 reference was collected on A100. Keep that distinction visible."""
    tags = ("m2fp8", "rtp170_tdiag", "adc4b", "adc4", "adcR", "adcRq8")
    result = []
    for row in records:
        if row["workload"] != "chat" or not row["run"].endswith(tags):
            continue
        require(int(row["positions"]) == 229227, "Wrong teacher-forcing denominator")
        result.append(dict(model=row["model"], device=row["device"], run=row["run"],
                           mnats=1000*float(row["kl"]), positions=int(row["positions"])))
    require(len(result) == 10, "Missing a chat condition")
    return result


def study():
    tools = rows("quality/tool_calls")
    long_kl = [dict(model=z["model"], treatment=z["noise"], windows=int(z["n"]),
                    length=z["metric"].split("_")[1], mnats=1000*float(z["value"]))
               for z in rows("quality/long_context") if z["metric"].startswith("kl_")]
    require(len(long_kl) == 12, "Unexpected long-context controls")
    sensitivity = [z for z in rows("quality/reduced_noise") if z["metric"] == "same_action"]
    return dict(long_kl=long_kl, h200_8b=sensitivity, actions=[a for m in ("8B", "32B")
                         for a in actions(rows("quality/actions_" + m.lower()), m)],
                ifeval=ifeval(rows("quality/ifeval")), chat=chat(rows("quality/teacher")),
                tests=len(tools), holm=sum(float(r["holm_p"]) < 0.05 for r in tools))


def report(result):
    print("Same next action as BF16 | 2,000 SWE contexts | 449 sessions per model")
    print("Relative to FP8 prefill, BF16 decode. Pass if paired 95% lower bound exceeds -3 pp.")
    print("Model   Scope                    Match    Difference [95% CI]       Pass")
    for a in result["actions"]:
        print(f"{a['model']:>4}   {a['arm']:<22}  {a['agreement']:>6.2%}   {a['diff_pp']:+5.2f}"
              f" [{a['lo_pp']:+5.2f}, {a['hi_pp']:+5.2f}] pp   {'yes' if a['clears_margin'] else 'no'}")
    print("Paired generation uses a numerical proxy. H200 timer arms do not generate answers.")
    scores = {x["run"]: float(x["share"]) for x in result["h200_8b"]}
    print(f"Independent H200 8B test: FP8 prompt {scores['pf8only']:.2%}, 1/8 variance {scores['lo8']:.2%}")
    print(f"BFCL group tests below 0.05 after Holm correction: {result['holm']} / {result['tests']}")
