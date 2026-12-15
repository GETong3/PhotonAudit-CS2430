"""Generate the three printed tables directly from the numerical studies."""
from .common import index, require


def comparisons(studies):
    ppl = index(studies["tiles"]["ppl"], "route", "model")
    first = []
    for route, title in [("widest_continuation", "Continuation only"),
                         ("widest_all", "Prefix and continuation")]:
        values = []
        for model, count in [("llama1b", 112), ("llama8b", 224)]:
            item = ppl[route, model]
            require(item["calls"] == count, f"Incomplete coverage for {model}")
            values.append(f"{item['delta_pct']:+.3f}%")
        first.append([title, *values])
    yield ("Protected Llama products", "Relative change in perplexity over 57,600 targets per arm.",
           ["Projections replaced", "Llama-1B", "Llama-8B"], first)

    times = index(studies["controls"]["projection"], "rows")
    second = []
    for m in (1, 256, 2048):
        p = times[(m,)]
        second.append([f"{m:,}", f"{p['gpu_us']:,.1f}", f"{p['split_us']:,.1f}",
                       f"{p['capped_us']:,.1f}", f"{p['capped_speed']:.2f}×"])
    yield ("Weight reads in a 32B layer",
           "Projections and SiLU in microseconds. The read floor uses one-token H200 profiles.",
           ["Tokens", "GPU", "Split", "Floor", "GPU / floor"], second)

    cells = index(studies["prefill"]["cells"], "model", "workload", "C")
    run = cells["32B", "agentx", 32]
    third = []
    for arm, title in [("native", "GPU only"), ("all_proj", "All projections external"),
                       ("split", "Split"), ("size", "By chunk size"), ("heads", "Heads"),
                       ("tick", "Heads, 1 ns")]:
        third.append([title, f"{run[arm+'_queue_s']:.1f}", f"{run[arm+'_ttft_s']:.1f}",
                      f"{run[arm+'_tps']:.2f}"])
    yield ("32B AgentX on H200 with 32 clients",
           f"Time to first token and rate cover {run['requests']:,} requests and "
           f"{run['output_tokens']:,} output tokens. The queue mean includes one warm-up request.",
           ["Policy", "Queue (s)", "TTFT (s)", "Tokens/s"], third)


def tex(value):
    """Typeset signs and multipliers consistently with the manuscript."""
    if value.endswith("%"):
        return f"${value[:-1]}\\%$"
    return value.replace("×", r"\(\times\)")


def write(studies, folder):
    doc = ["# PhotonAudit results", "", "Rebuild the tables with `python -m audit all --out build`.", ""]
    for number, (title, description, header, cells) in enumerate(comparisons(studies), 1):
        doc.extend([f"## Table {number}. {title}", "", description, ""])
        lines = []
        for line in [header, ["---"] + ["---:"] * (len(header) - 1), *cells]:
            doc.append("| " + " | ".join(line) + " |")
        doc.append("")
        for row in cells:
            require(len(row) == len(header), "Incomplete row")
            lines.append(" & ".join(map(tex, row)) + r" \\")
        (folder / f"table{number}.tex").write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    (folder / "tables.md").write_bytes(("\n".join(doc)).encode("utf-8"))
