"""Write analysis data and portable figures in the same format for both phases."""
import json

from . import figures, overview, playback, tables
from .common import rows, write_table


def run(studies, folder, prefix):
    results = {}
    for name, module in studies.items():
        print()
        results[name] = module.study()
        module.report(results[name])
    if folder is not None:
        folder.mkdir(exist_ok=True, parents=True)
        out = folder / f"{prefix}.json"
        out.write_bytes((json.dumps(results, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        for name, result in results.items():
            for kind, values in result.items():
                if isinstance(values, list):
                    write_table(folder / f"{name}_{kind}.csv", values)
        if "baseline" in results:
            overview.roofline(results["baseline"], folder / "roofline.svg")
        if "routing" in results:
            overview.dispatch(results["routing"], folder / "dispatch.svg")
        if "boundary" in results:
            overview.compute(results["boundary"], folder / "boundary.svg")
        if "trace" in results:
            playback.write(folder / "replay.html")
            print("Interactive H200 trace:", folder / "replay.html")
        if "decode" in results:
            figures.decode(rows("decode/admission"), results["decode"], folder / "decode.svg")
        if "prefill" in results:
            figures.prefill(results["prefill"]["cells"], folder / "prefill.svg")
        if "quality" in results:
            figures.quality(results["quality"]["actions"], folder / "quality.svg")
        if prefix == "all":
            tables.write(results, folder)
            print(f"\nReport tables: {folder / 'tables.md'} and table1.tex to table3.tex")
        print(f"Results written to {folder}")
