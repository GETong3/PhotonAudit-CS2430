"""Check identities inside each server run as well as its totals."""
import unittest

from audit import playback, trace
from audit.common import rows


class RequestTrace(unittest.TestCase):
    def setUp(self):
        self.jobs = rows("prefill/jobs")
        self.windows = rows("prefill/windows")
        self.events = rows("prefill/requests")

    def restore(self):
        return trace.reconstruct(self.jobs, self.windows, self.events)

    def test_every_counter_window(self):
        result, diffs = self.restore()
        self.assertEqual(self.jobs, result)
        self.assertEqual(len(self.events), 9312)
        self.assertEqual([d["sooner"] for d in diffs], [128, 128])
        self.assertAlmostEqual(diffs[0]["median_saved_s"], 403.63, places=2)
        self.assertAlmostEqual(diffs[1]["p90_heads_s"], 368.01, places=2)

    def test_swapped_prompts_preserve_totals(self):
        window = next(w for w in self.windows if w["job"] == "1879185" and w["arm"] == "heads")
        # Permute lengths in one arm without changing its total input or output.
        a = [q for q in self.events if q["run"] == window["run"] and int(q["cached"]) == 0]
        left, right = a[0], next(q for q in a if q["prompt"] != a[0]["prompt"])
        left["prompt"], right["prompt"] = right["prompt"], left["prompt"]
        with self.assertRaisesRegex(ValueError, "Changed request"):
            self.restore()

    def test_duplicate_call(self):
        self.events.append(self.events[0].copy())
        with self.assertRaisesRegex(ValueError, "Duplicate request"):
            self.restore()

    def test_first_token_before_submission(self):
        self.events[1]["first_ns"] = "0"
        with self.assertRaisesRegex(ValueError, "Invalid event order"):
            self.restore()

    def test_queue_window(self):
        self.windows[0]["queue_n1"] = self.windows[0]["queue_n0"]
        with self.assertRaisesRegex(ValueError, "warm-up"):
            self.restore()

    def test_twenty_minute_checkpoint(self):
        panels = playback.samples()
        self.assertEqual([p["label"] for p in panels], ["GPU only", "Split", "Heads"])
        self.assertEqual([sum(end <= 1210 for *_, end in p["events"]) for p in panels], [54, 66, 128])
        for p in panels:
            self.assertLessEqual(max(e[-1] for e in p["events"]), p["secs"])
            self.assertAlmostEqual(len(p["board"]), p["secs"], delta=1)

    def test_energy_bins(self):
        traces = trace.power()
        self.assertEqual(sum(int(p["n"]) for data in traces.values() for p in data), 70703)
