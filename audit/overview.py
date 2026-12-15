"""Small, dependency-free SVGs for the two experiments and their common starting point."""
from math import log10

from .figures import Canvas, INK, BLUE, TEAL, ORANGE, LINE

SKY, NAVY = "#2778AE", "#172F69"


def scale(low, high, start, end):
    return lambda v: start + (v - low) * (end - start) / (high - low)


def axes(c, x, y, xticks, yticks, left, bottom, right, xlabel, ylabel, fmt=str):
    for k in yticks:
        c.line(left, y(k), right, y(k))
        c.label(left - 12, y(k) + 6, k, 15, anchor="end")
    for k in xticks:
        c.line(x(k), bottom, x(k), bottom + 5, INK)
        c.label(x(k), bottom + 24, fmt(k), 15, anchor="middle")
    c.line(left, bottom, right, bottom, INK)
    c.label((left + right) / 2, bottom + 53, xlabel, 17, anchor="middle")
    c.label(left, 111, ylabel, 16, bold=True)


def note(c, y, title, lines, color):
    c.label(670, y, title, 20, color, bold=True)
    for i, line in enumerate(lines):
        c.label(670, y + 27 + i * 22, line, 17, INK)


def roofline(result, path):
    c = Canvas("Two different limits in the same model",
               "RTX 5090   /   Llama 1B and 8B   /   BF16 GPU timings with derived work and bytes", 457)
    sx = scale(log10(0.65), log10(4300), 62, 622)
    sy = scale(log10(0.48), log10(420), 389, 127)
    x, y = lambda v: sx(log10(v)), lambda v: sy(log10(v))
    axes(c, x, y, [1, 10, 100, 1000], [1, 10, 100], 62, 389, 622,
         "Arithmetic intensity (FLOP/byte)", "Throughput (TFLOP/s)", lambda v: f"{v:,}")
    ridge, peak = result["ridge_flop_per_byte"], result["sample_max_tflop_s"]
    c.line(62, y(0.65 * peak / ridge), x(ridge), y(peak), ORANGE, 2.4)
    c.line(x(ridge), y(peak), 622, y(peak), ORANGE, 2.4)
    c.label(76, 162, "1.792 TB/s nominal", 16, ORANGE, bold=True)
    c.line(198, 169, x(13), y(13 * peak / ridge) - 5, ORANGE)
    c.label(620, 137, f"{peak:.1f} TFLOP/s observed", 15, ORANGE, "end", True)
    for p in result["points"]:
        px, py = x(p["flop_per_byte"]), y(p["tflop_s"])
        col = NAVY if p["phase"] == "prefill" else SKY
        c.items.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.1" fill="{col}" opacity="0.46"/>')
    c.label(329, 321, "Decode", 18, SKY, bold=True)
    c.line(319, 314, x(8) + 10, y(6), SKY, 1.7)
    c.label(572, 247, "Prefill", 18, NAVY, "end", True)
    c.line(543, 224, x(1120), y(152) + 7, NAVY, 1.7)
    a, b = result["phases"]
    note(c, 135, f"Decode    {a['median_flop_per_byte']:.2f} FLOP/byte",
         ["One weight read serves very few tokens.", "Split the rows across two weight stores.",
          "Measure when the slower branch finishes."], SKY)
    note(c, 265, f"Prefill    {b['median_flop_per_byte']:.2f} FLOP/byte",
         ["A prompt reuses each weight many times.", "Raise compute throughput and keep wide",
          "intermediate results close to their consumer."], NAVY)
    c.label(670, 396, f"{a['records']:,} timings per phase. Labels show medians.", 15)
    c.label(670, 419, "The lines use peak bandwidth and the sample maximum.", 15)
    c.save(path)


def dispatch(result, path):
    c = Canvas("A second weight store helps small batches",
               "Qwen3-32B   /   Gate and up projections   /   H200 with a concurrent timer for eight 16 × 16 banks", 437)
    x, y = scale(1, 32, 65, 620), scale(40, 160, 359, 129)
    axes(c, x, y, [1, 4, 8, 12, 16, 20, 24, 28, 32], [50, 75, 100, 125, 150], 65, 359, 620,
         "Physical token rows in the captured batch", "Median time per call (µs)")
    d = [p for p in result["policy"] if p["group"] == "gate_up_proj"]
    for key, color, name, xpos in (("native", BLUE, "GPU only", 306), ("join", TEAL, "GPU + timer", 460)):
        c.line(xpos, 106, xpos + 21, 106, color, 3)
        c.label(xpos + 28, 111, name, 16, color, bold=True)
        pts = [(x(p["M"]), y(p[f"odd_{key}_us"])) for p in d]
        for left, right in zip(pts, pts[1:]):
            c.line(*left, *right, color, 2.7)
        for xx, yy in pts:
            c.dot(xx, yy, color)
    note(c, 132, "Small batches", [f"One row takes {d[0]['odd_native_us']:.2f} µs on the H200.",
         f"The split takes {d[0]['odd_join_us']:.2f} µs including the wait."], TEAL)
    note(c, 238, "The first reversal", ["The split first loses at 15 rows. It wins again",
         "at 17 when the GPU timing changes abruptly."], BLUE)
    c.label(670, 333, "Each point uses 11 paired blocks on odd layers.", 16)
    c.label(670, 358, "Only even layers determine which calls move.", 16)
    c.label(670, 383, "This timing study uses the 20 GBd profile.", 16)
    c.save(path)


def compute(result, path):
    c = Canvas("Balance the two branches of the MLP",
               "Qwen3-32B   /   2,048 prompt rows   /   Projected 90-bank engine at 15.3 GBd over a 450 GB/s link", 451)
    x, y = scale(0, 50, 64, 620), scale(0, 785, 375, 125)
    axes(c, x, y, range(0, 51, 10), [0, 200, 400, 600], 64, 375, 620,
         "Intermediate channels on the GPU (%)", "Time per branch (µs)")
    sample = [p for p in result["shares"] if p["M"] == 2048 and p["gpu_pct"] <= 50]
    best = result["optima"][-1]
    c.line(x(best["gpu_pct"]), 134, x(best["gpu_pct"]), 375, ORANGE, 1.65)
    c.label(x(best["gpu_pct"]) + 9, 151, f"{best['gpu_pct']:.0f}%", 18, ORANGE, bold=True)
    for key, color, name, xpos in (("gpu", BLUE, "H200", 326), ("external", TEAL, "Projected engine", 431)):
        c.line(xpos, 106, xpos + 21, 106, color, 3)
        c.label(xpos + 28, 111, name, 16, color, bold=True)
        pts = [(x(p["gpu_pct"]), y(p[key + "_us"])) for p in sample]
        for left, right in zip(pts, pts[1:]):
            c.line(*left, *right, color, 2.7)
        for xx, yy in pts:
            c.dot(xx, yy, color)
    note(c, 128, "Eight small banks", [
         f"Computing this same share at 20 GBd takes",
         f"at least {result['eight_bank_core_us']/1000:.2f} ms. A full H200 block takes {best['native_us']/1000:.2f} ms."], BLUE)
    note(c, 229, "Ninety 48 × 48 banks", [f"The retained H200 channels take {best['gpu_us']:.2f} µs.",
         f"The external branch takes {best['external_us']:.2f} µs in the model.",
         "The slower branch sets the completion time."], TEAL)
    c.label(670, 361, "We test 21 shares. The plot shows the first 11.", 16)
    c.label(670, 386, "The server experiment also includes attention,", 16)
    c.label(670, 408, "queueing and decode.", 16)
    c.save(path)
