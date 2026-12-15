"""Exercise the data path into all three printed tables."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit import controls, prefill, tables, tiles
from audit.common import ROOT, rows


def studies():
    return dict(controls=controls.study(), prefill=prefill.study(), tiles=tiles.study())


class Article(unittest.TestCase):
    def test_public_copy(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            tables.write(studies(), folder)
            self.assertEqual((ROOT / "docs/tables.md").read_bytes(),
                             (folder / "tables.md").read_bytes())
            for n, count in enumerate((2, 3, 6), 1):
                lines = (folder / f"table{n}.tex").read_text(encoding="ascii").splitlines()
                self.assertEqual(len(lines), count)
                self.assertTrue(all(line.endswith(r"\\") for line in lines))

    def test_follow_only_the_matching_row(self):
        # Perturb one server statistic in memory. Only its printed entry should move.
        runs = rows("prefill/jobs")
        data = studies()
        before = list(tables.comparisons(data))
        for row in runs:
            if (row["model"], row["workload"], row["C"], row["arm"]) == ("32B", "agentx", "32", "heads"):
                row["vllm_queue_ms_mean"] = "125000.0"
        data["prefill"]["cells"] = prefill.compare(runs)
        after = list(tables.comparisons(data))
        self.assertEqual(before[:2], after[:2])
        self.assertEqual(after[2][-1][4][1], "125.0")
        self.assertEqual(sum(a != b for x, y in zip(before[2][-1], after[2][-1])
                             for a, b in zip(x, y)), 1)

    def test_wrong_coverage(self):
        data = studies()
        for row in data["tiles"]["ppl"]:
            if row["route"] == "widest_all":
                row["calls"] -= 1
        with self.assertRaisesRegex(ValueError, "Incomplete coverage"):
            list(tables.comparisons(data))
