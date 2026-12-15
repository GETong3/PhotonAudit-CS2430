import unittest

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

    def test_no_empty_branch(self):
        for x in (0, 1, 3):
            with self.assertRaises(ValueError):
                plan(x)
        with self.assertRaises(ValueError):
            plan(.2, 0)
