"""Portable SVG figures built from computed values. No charting dependency."""
from html import escape

INK, BLUE, TEAL, ORANGE, LINE = "#111725", "#2F4B8F", "#126D64", "#AC332C", "#DFE4EF"


class Canvas:
    def __init__(self, title, subtitle, height):
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" '
                      f'viewBox="0 0 1120 {height}" font-family="Arial,sans-serif" fill="{INK}">',
                      f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="white"/>']
        self.label(28, 39, title, 25, bold=True)
        self.label(28, 68, subtitle, 17)

    def label(self, x, y, txt, size=16, color=INK, anchor="start", bold=False):
        self.items.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(txt))}</text>')

    def line(self, x1, y1, x2, y2, color=LINE, stroke=1.3):
        self.items.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" '
                          f'stroke="{color}" stroke-width="{stroke}"/>')

    def dot(self, x, y, color):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" stroke="white" stroke-width="1.5" fill="{color}"/>')

    def save(self, path):
        path.write_bytes(("\n".join(self.items + ["</svg>"]) + "\n").encode("utf-8"))


def prefill(cells, path):
    c = Canvas("Long prompts benefit most from head-local attention",
               "H200 with a timed endpoint. Output token rate relative to native vLLM. Each point is one matched run.", 428)
    for panel, workload in enumerate(("swe", "agentx")):
        left = 88 + panel * 543
        c.label(left-58, 110, "ab"[panel], 21, bold=True)
        c.label(left, 110, ["SWE", "AgentX"][panel], 20, bold=True)
        c.line(left, 128, left, 344, INK)
        for yy in (1.0, 1.5, 2.0, 2.5):
            c.line(left-5, 344-135*(yy-1), left, 344-135*(yy-1), INK)
        def y(ratio):
            return 344 - 135 * (ratio - 1)
        for tick in (1, 1.5, 2, 2.5):
            c.line(left, y(tick), left+340, y(tick), INK if tick == 1 else LINE)
            c.label(left-12, y(tick)+5, f"{tick:.1f}x", 15, anchor="end")
        for i, n in enumerate((1, 8, 32)):
            c.label(left+37+150*i, 380, n, 16, anchor="middle")
        c.label(left+188, 408, "Concurrent clients", 16, anchor="middle")
        for model, color in (("8B", BLUE), ("32B", TEAL)):
            trace = sorted([a for a in cells if a["model"] == model and a["workload"] == workload],
                           key=lambda a: a["C"])
            points = [(left+37+150*i, y(a["speed"])) for i, a in enumerate(trace)]
            for a, b in zip(points, points[1:]):
                c.line(*a, *b, color, 3)
            for x, yy in points:
                if model == "8B":
                    c.items.append(f'<rect x="{x-5.25}" y="{yy-5.25:.3f}" width="10.5" height="10.5" '
                                   f'fill="white" stroke="{color}" stroke-width="2.2"/>')
                else:
                    c.dot(x, yy, color)
            c.label(x+12, yy + (16 if model == "8B" else -4), f"{model}  {trace[-1]['speed']:.2f}x", 16, color, bold=True)
    c.save(path)


def quality(records, path):
    c = Canvas("Where can we introduce numerical error?",
               "Difference in exact next-action agreement with BF16, relative to FP8 prefill. 2,000 SWE contexts per model.", 466)
    x = lambda pp: 700 + 42 * pp
    for tick in (-8, -6, -4, -2, 0, 2, 4):
        c.line(x(tick), 116, x(tick), 389, INK if tick == 0 else LINE)
        c.label(x(tick), 409, f"{tick:+d}" if tick else 0, anchor="middle")
    c.line(x(-3), 106, x(-3), 389, ORANGE, 2)
    c.label(x(-3), 99, "Margin -3 pp", 16, ORANGE, "middle", True)
    c.label(909, 100, "Difference [95% CI]", 17, bold=True)
    for i, item in enumerate(records):
        y = 132 + 31 * i + 17 * (i // 4)
        if i == 4:
            c.line(30, y-25, 1091, y-25)
        color = TEAL if item["clears_margin"] else BLUE
        c.label(30, y+5, item["model"], 17, bold=True)
        c.label(89, y+5, item["arm"], 17)
        lo, hi, mid = item["lo_pp"], item["hi_pp"], item["diff_pp"]
        c.line(x(lo), y, x(hi), y, color, 3)
        c.dot(x(mid), y, color)
        c.label(909, y+5, f"{mid:+.2f} [{lo:+.2f}, {hi:+.2f}]", 16, color, bold=True)
    c.label(29, 446, "Paired session resampling (449 sessions). A route passes when the lower end lies to the right of the margin.", 16)
    c.save(path)


def decode(records, result, path):
    """Color one box per call. Ineligible calls remain visible."""
    from .decode import screen
    c = Canvas("Where does the single-token decode schedule send work?",
               "Qwen3-32B. The GPU keeps QKV and the leading 30% of each selected output. Each box is one tested call.", 430)
    colors = {"route": TEAL, "error": "#C3C7E6", "sram": ORANGE, "calibration": "#51576B"}
    names = {"route": "Routed", "error": "Above 2% error", "sram": "Address timing", "calibration": "Calibration"}
    for x, reason in zip((144, 320, 602, 854), names):
        c.items.append(f'<rect x="{x}" y="93" width="15" height="15" fill="{colors[reason]}"/>')
        c.label(x+23, 107, f"{names[reason]} ({result['mask']['reasons'][reason]})", 16)
    for idx, (kind, label) in enumerate([("o_proj", "Attention O"), ("gate_up_proj", "Gate / up"), ("down_proj", "Down")]):
        y = 134 + idx * 39
        c.label(28, y + 22, label, 17, bold=True)
        for row in records:
            if row["group"] != kind:
                continue
            reason = screen(row)
            x = 144 + int(row["layer"]) * 14
            c.items.append(f'<rect x="{x}" y="{y}" width="12" height="32" fill="{colors[reason]}"/>')
            if row["resolved_symbol_GBd"] == "4" and reason == "route":
                c.label(x+6, y+22, "4", 14, "#FFFFFF", "middle", True)
        c.label(1092, y + 22, str(result["mask"]["kept"][kind]), 18, TEAL, "end", True)
    for layer in (*range(0, 61, 4), 63):
        c.label(150 + layer * 14, 269, layer, 15, anchor="middle")
    c.label(592, 294, "Decoder layer", 17, anchor="middle")
    c.line(28, 310, 1090, 310)
    c.label(28, 346, "Timing rule", 18, bold=True)
    c.label(180, 346, "All selected calls use 5 GBd except gate/up in layer 57, which uses 4 GBd.", 18)
    c.label(28, 387, "Work moved", 18, bold=True)
    totals = next(z for z in result["coverage"] if z["calls"] == 144 and "256" in z["operators"])
    c.label(180, 387, f'{totals["off_gpu"]:.2%} of block projection MACs leave the GPU. The optical array does {totals["optical"]:.2%}.', 18)
    c.save(path)
