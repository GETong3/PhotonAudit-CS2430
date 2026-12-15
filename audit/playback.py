"""An offline view of the request and power records for the main 32-client run."""
import json
from pathlib import Path

from .common import rows, require
from .trace import load, power


def samples():
    jobs, _ = load()
    bins = power()
    events = rows("prefill/requests")
    windows = rows("prefill/windows")
    panels = []
    for name, label in (("native", "GPU only"), ("split", "Split"), ("heads", "Heads")):
        [window] = [w for w in windows if w["job"] == "1879185" and w["arm"] == name]
        [job] = [j for j in jobs if j["job"] == window["job"] and j["arm"] == name]
        points = [[int(q["client"]), int(q["ordinal"])] +
                  [round(int(q[t])/1e9, 6) for t in ("start_ns", "first_ns", "end_ns")]
                  for q in events if q["run"] == window["run"]]
        require(len(points) == 128, "Missing event")
        panels.append(dict(label=label, secs=int(window["elapsed_ns"])/1e9, events=points,
                           board=[int(b["mean_mw"])/1000 for b in bins[name]],
                           tps=float(job["output_tps"])))
    return panels


def write(path):
    panels = samples()
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(panels, allow_nan=False, separators=(",", ":"))
    path.write_bytes(template.replace("__PANELS__", data).encode("utf-8"))
