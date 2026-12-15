"""Check the physical and statistical assumptions on which a placement depends."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

from audit import controls, decode, device, energy, figures, prefill, quality, threshold, tiles
from audit.common import rows
from runtime.prefill.replay import get_chains
from runtime.swe_action_compare import actions


class Boundaries(unittest.TestCase):
    def test_exact_digit_controls(self):
        study = tiles.study()
        self.assertEqual(study["stress"], {"pass": 64, "fail": 30, "borderline": 2})
        self.assertAlmostEqual(study["dots"][-1]["worst_pct"], 2.63327520)
        self.assertAlmostEqual(study["dots"][1]["pooled_pct"], 0.71213863)
        local = [r for r in study["timing"] if r["model"] == "llama8b" and r["feed"] == 1.792]
        self.assertEqual([r["limit"] for r in local], ["core"] + ["weights"] * 3)
        self.assertTrue(all(abs(r["subtotal_ms"] - 12.187) < 0.001 for r in local[1:]))

    def test_coverage_denominators(self):
        a = decode.coverage(rows("decode/candidate"))
        self.assertAlmostEqual(a[4]["optical"], 0.467203251)
        self.assertGreater(a[3]["off_gpu"], a[4]["off_gpu"])
        self.assertGreater(a[4]["off_gpu"], a[4]["optical"])
        self.assertGreater(a[4]["off_gpu"], a[5]["off_gpu"])

    def test_measured_pulses(self):
        records = rows("decode/pulses")
        out = tiles.pulses(records)
        self.assertAlmostEqual(out["median_r"], 0.97974929, places=6)
        self.assertAlmostEqual(out["direct_mv"], 11.689657, places=5)
        self.assertAlmostEqual(out["fitted_mv"], 8.703678, places=5)
        with self.assertRaisesRegex(ValueError, "trace"):
            tiles.pulses(records[1:])

    def test_later_position(self):
        records = rows("decode/layer57")
        admission = rows("decode/admission")
        self.assertAlmostEqual(decode.position_check(records, admission), 1.9912761141632258)
        with self.assertRaisesRegex(ValueError, "four positions"):
            decode.position_check(records[:-1], admission)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            decode.position_check(records + [records[0]], admission)

    def test_answer_is_not_a_token(self):
        records = rows("decode/arc")
        self.assertEqual(decode.answer_check(records), dict(correct=29, changed=0, token_matches=284))
        with self.assertRaisesRegex(ValueError, "Incomplete ARC"):
            decode.answer_check(records[1:])
        bad = next(record for record in records if record["mode"] == "fixed_lane")
        bad["registered_calls"] = "1691"
        with self.assertRaisesRegex(ValueError, "residual"):
            decode.answer_check(records)

    def test_invalid_queue(self):
        for field in ("nan", "inf", "-1"):
            with self.subTest(value=field):
                row = dict(rows("prefill/jobs")[0], vllm_queue_ms_mean=field)
                with self.assertRaisesRegex(ValueError, "queue"):
                    prefill.validate_run(row)

    def test_calibration(self):
        needed = threshold.required_bits(15.3)
        weighted = threshold.required_bits(15.3, rule="average")
        self.assertGreater(needed, weighted)
        self.assertGreater(weighted, 9.4)
        self.assertAlmostEqual(needed, 9.725, places=3)
        self.assertGreaterEqual(device.clocks(47, needed)[1]["strict"], 15.3)
        self.assertLess(device.clocks(47, needed - 0.001)[1]["strict"], 15.3)
        self.assertIsNone(threshold.required_bits(15.3, mw=50))
        with self.assertRaises(ValueError):
            threshold.required_bits(-0.01)

    def test_weight_floor(self):
        a = controls.study()
        self.assertEqual(len(a["validation"]), 11)
        lo, hi = a["projection"][0], a["projection"][-1]
        self.assertAlmostEqual(lo["capped_speed"], 140.1/134.6)
        self.assertAlmostEqual(hi["capped_speed"], 1292.7/600.4)
        self.assertEqual(hi["capped_us"], hi["split_us"])

    def test_scores(self):
        fp8, low, main = controls.prompt_scores()[:3]
        self.assertEqual((fp8["gsm8k_runs"], fp8["ifeval_strict_runs"]), (3, 5))
        self.assertEqual((main["gsm8k_runs"], main["ifeval_strict_runs"]), (2, 4))
        self.assertAlmostEqual(main["ifeval_strict_pct"], 81.52, places=2)
        self.assertLess(main["ifeval_strict_pct"], low["ifeval_strict_pct"])

    def test_board_distinction(self):
        a = energy.study()
        arm, = [v for v in a["prefill"] if v["job"] == "1879185" and v["C"] == 32 and v["arm"] == "heads"]
        self.assertAlmostEqual(arm["busy_j"], 50.0014, places=4)
        self.assertLess(arm["gpu_j"], arm["busy_j"])
        self.assertLess(arm["busy_j"], arm["on_j"])
        self.assertEqual((a["optical_actions"], a["digital_actions"]), (186, 189))
        self.assertAlmostEqual(a["kl_ratio"], 4.853/5.515)
        with self.assertRaisesRegex(ValueError, "Unmatched trace seeds"):
            energy.tier_means(rows("decode/clock_power")[1:])

    def test_tool_order(self):
        first = '<tool_call>{"name":"read","arguments":{"line":2}}</tool_call>'
        second = '<tool_call>{"name":"mark","arguments":{}}</tool_call>'
        self.assertNotEqual(actions(first + second), actions(second + first))
        self.assertNotEqual(actions(first + second), actions(first))
        self.assertEqual(actions("No call."), actions("Another answer without calls."))

    def test_replay(self):
        with TemporaryDirectory() as folder:
            trace = Path(folder) / "inputs.jsonl"
            trace.write_text('{"sub_requests": []}\n')
            with self.assertRaisesRegex(ValueError, "nonempty"):
                get_chains(trace, 1, 2, 6, "test")
            turn = dict(input_tok_ids=[100, 202], input_toks=5, output_toks=2, tool_duration_ns=1000000)
            trace.write_text(json.dumps({"sub_requests": [turn, turn]}))
            result = get_chains(trace, 1, 2, 6, "test")
            self.assertEqual(result, get_chains(trace, 1, 2, 6, "test"))
            a, b = result[0]
            self.assertEqual(a[2], b[2])
            self.assertEqual((len(a[2]), a[3], a[4], b[4]), (5, 2, 0.001, 0))

    def test_render(self):
        with TemporaryDirectory() as folder:
            for func, data, counts in [(figures.quality, quality.study()["actions"], (8, 0)),
                                       (figures.prefill, prefill.study()["cells"], (6, 6))]:
                doc = Path(folder) / "plot.svg"
                func(data, doc)
                root = ET.parse(doc)
                circles = root.findall(".//{*}circle")
                squares = [v for v in root.findall(".//{*}rect") if v.get("width") == v.get("height") != "100%"]
                self.assertEqual((len(circles), len(squares)), counts)


if __name__ == "__main__":
    unittest.main()
