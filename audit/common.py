"""Shared input, pairing and verification rules. Do not impute missing measurements."""
import csv
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(study):
    with (DATA / f"{study}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def index(records, *fields):
    """A key names exactly one measurement. Never let a later entry overwrite it."""
    result = {}
    for record in records:
        key = tuple(record[f] for f in fields)
        require(key not in result, f"Duplicate {fields} = {key}")
        result[key] = record
    return result


def paired(records, match, arm, reference, invariants):
    """Yield each treatment with its own control, checking the common work first."""
    controls = index((r for r in records if r[arm] == reference), *match)
    index(records, *match, arm)
    for row in records:
        key = tuple(row[k] for k in match)
        require(key in controls, f"No {reference} control for {key}")
        base = controls[key]
        for field in invariants:
            require(row[field] != "" and row[field] == base[field],
                    f"Mismatch in {field} at {key}, {row[arm]}")
        if row[arm] != reference:
            yield base, row


def close(x, y, tol=1e-7):
    require(math.isclose(float(x), float(y), abs_tol=tol, rel_tol=1e-9),
            f"Expected {y}, received {x}")


def verify(folder=ROOT):
    """Hash the released inputs and research kernels before loading the results."""
    manifest = folder / "checksums.sha256"
    expected = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        require(name not in expected, f"Duplicate checksum for {name}")
        expected.add(name)
        observed = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        require(observed == sha, f"Changed input: {name}")
    data = {f.relative_to(folder).as_posix() for f in (folder / "data").rglob("*.csv")}
    require(data and data <= expected, "An input table is missing from the manifest")
    return len(expected)


def write_table(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
