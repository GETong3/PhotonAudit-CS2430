import json
import unittest

from audit.common import DATA

from experiments.mlp_join import plan


class ChannelPlan(unittest.TestCase):
    def test_twenty_percent_local(self):
        kept, base = plan(.2, 450)
        self.assertEqual(kept, 5120)
        faster = plan(.2, 900)[1]
        # Two 2048 x 5120 BF16 transfers at twice the link speed.
        expected = 2 * 2048 * 5120 * 2 * (1/450 - 1/900)
        self.assertAlmostEqual(base - faster, expected, delta=1)
        self.assertAlmostEqual(base/1000, 299.81, places=2)

    def test_captured_layer_record(self):
        run = json.loads((DATA / "prefill/mlp_join.json").read_text(encoding="utf-8"))
        self.assertTrue(run["captured"])
        self.assertEqual((run["layer"], run["rows"]), (0, 96))
        self.assertEqual([k["kept"] for k in run["error"]], list(range(1280, 25600, 1280)))
        self.assertAlmostEqual(run["error"][3]["missing_pct"], 80.208, places=3)
        self.assertAlmostEqual(run["error"][3]["joined_pct"], .3423, places=4)
        self.assertEqual([k["link_GBs"] for k in run["stream_check"]], [450, 900])
        for item in run["stream_check"]:
            self.assertEqual(item["delay_ns"], plan(.2, item["link_GBs"])[1])
            self.assertEqual((item["replays"], item["elements"]), (8, 2048 * 5120))

    def test_no_empty_branch(self):
        for x in (0, 1, 3):
            with self.assertRaises(ValueError):
                plan(x)
        with self.assertRaises(ValueError):
            plan(.2, 0)
