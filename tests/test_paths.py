"""Independent checks of the two phase entry points and their decision boundaries."""
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from json import loads
from pathlib import Path
from tempfile import TemporaryDirectory

from audit import baseline
from audit.__main__ import DECODE, PREFILL, run
from audit.common import rows
from decode import routing
from decode.__main__ import main as decode_main
from prefill import boundary
from prefill.__main__ import main as prefill_main


class KernelAndReceiver(unittest.TestCase):
    def test_shape_derived_limits(self):
        study = baseline.study()
        self.assertEqual(study["shapes"], 66)
        self.assertAlmostEqual(study["sample_max_tflop_s"], 237.232, places=3)
        self.assertAlmostEqual(study["ridge_flop_per_byte"], 132.38, places=2)
        for key, count in (("decode", 1803), ("prefill", 11)):
            below = [r for r in study["points"]
                     if r["phase"] == key and r["flop_per_byte"] < study["ridge_flop_per_byte"]]
            self.assertEqual(len(below), count)
            if key == "prefill":
                self.assertEqual({r["projection"] for r in below}, {"lm_head"})

    def test_masked_prompt_shape(self):
        data = rows("baseline/graph_kernels")
        next(r for r in data if r["projection"] == "o_proj" and r["phase"] == "prefill")["M"] = "1"
        with self.assertRaisesRegex(ValueError, "M does not match"):
            baseline.kernel_points(data, rows("baseline/graph_runs"))

    def test_invalid_duration(self):
        data = rows("baseline/graph_kernels")
        data[0]["median_us"] = "nan"
        with self.assertRaisesRegex(ValueError, "Invalid measured"):
            baseline.kernel_points(data, rows("baseline/graph_runs"))

    def test_guarded_analog_choice(self):
        sweep, check = rows("baseline/analog_sweep"), rows("baseline/analog_selected")
        result = baseline.analog(sweep[::-1], check)
        self.assertEqual([(x["guard_edge_GBd"], x["GBd"]) for x in result],
                         [(115, 110), (150, 140)])
        next(r for r in check if r["arch"] == "P256")["rate_GBd"] = "150"
        with self.assertRaisesRegex(ValueError, "guarded sweep"):
            baseline.analog(sweep, check)

    def test_clock_reserve(self):
        data = rows("baseline/digits")
        chosen = baseline.protected_clock(data)
        self.assertEqual((chosen["screen_GBd"], chosen["protected_GBd"], chosen["slots"]), (280, 240, 124))
        self.assertAlmostEqual(chosen["cell_Gword_s"], 240 / 124)
        # Disqualifying only the selected clock should change the answer, not the input ceiling.
        next(r for r in data if r["response"] == "flat" and r["rate_GBd"] == "240")["wrong"] = "1"
        self.assertEqual(baseline.protected_clock(data)["protected_GBd"], 220)

    def test_detector_and_drive_limits(self):
        for field, value in (("hits", "1"), ("peak_mA", "3.0"), ("driver_V", "1.26")):
            data = rows("baseline/digits")
            next(r for r in data if r["response"] == "flat" and r["rate_GBd"] == "240")[field] = value
            with self.subTest(field=field):
                result = baseline.protected_clock(data)
                self.assertEqual((result["response"], result["protected_GBd"]), ("native", 220))

    def test_matched_dot_outputs(self):
        pairs = rows("baseline/power")
        low, high = baseline.dot_error(pairs)
        self.assertAlmostEqual(low["sigma_pct_span"], 0.4681903)
        self.assertAlmostEqual(high["sigma_pct_span"], 0.2612586)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            baseline.dot_error(pairs[:-1] + pairs[:1])


class RowDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = routing.study()

    def test_graph_receipts(self):
        policy = self.study["policy"]
        self.assertEqual(sum(r["selected"] for r in policy), 58)
        self.assertEqual(sum(r["captured"] for r in policy), 15)
        gate = [r for r in policy if r["group"] == "gate_up_proj"]
        self.assertEqual([r["M"] for r in gate if r["selected"]], list(range(1, 14)) + [17])
        self.assertEqual([r["M"] for r in gate if r["captured"]], [1, 2, 4, 8])
        self.assertEqual(next(r["M"] for r in gate if r["odd_join_us"] > r["odd_native_us"]), 15)
        self.assertLess(gate[16]["odd_join_us"], gate[16]["odd_native_us"])

    def test_odd_layers_never_select(self):
        data = rows("decode/operator_pairs")
        for row in data:
            if row["layer_bin"] == "odd":
                row["parallel_direct_us"] = str(float(row["native_fp8_us"]) * 10)
        changed = routing.calibration(data)
        self.assertTrue(all(row["odd_ratio"] > 9 for row in changed))
        self.assertEqual([r["selected"] for r in changed], [r["selected"] for r in self.study["policy"]])

    def test_wrong_ids_and_timer(self):
        for field, value in (("layer_ids", "0"), ("timer_offset_ns", "-1"), ("side_service_ns", "999999")):
            records = rows("decode/operator_pairs")
            records[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                routing.calibration(records)

    def test_replacing_a_captured_size(self):
        receipts = rows("decode/captured")
        r = next(d for d in receipts if d["captured_M"] == "8" and d["group"] == "gate_up_proj")
        r["captured_M"] = "17"
        duration = next(p["service_ns"] for p in self.study["policy"]
                        if p["group"] == "gate_up_proj" and p["M"] == 17)
        r["absolute_service_ns"] = str(duration)
        r["verified_programmed_ns"] = str(duration - int(r["timer_node_offset_ns"]))
        with self.assertRaisesRegex(ValueError, "Graph receipts"):
            routing.validate_policy(self.study["policy"], rows("decode/policy_32b"), receipts)

    def test_budget_and_denominator(self):
        b = self.study["budget"]
        self.assertEqual(len(b), 64)
        self.assertEqual(next(r["M"] for r in b if r["core_us"] > r["feed_us"]), 11)
        self.assertEqual(next(r["M"] for r in b if r["join_proxy_us"] > r["fp8_proxy_us"]), 14)
        self.assertAlmostEqual(routing.gate_budget(1, 2.4)["feed_us"], b[0]["feed_us"] * 2)
        record = next(r for r in self.study["coverage"] if r["workload"] == "agentx" and r["C"] == 1)
        self.assertAlmostEqual(record["trace_fraction"], 4739 / 120067 * 14579367936 / 31205621760)
        self.assertGreater(record["eligible_steps"] / record["steps"], 0.98)

    def test_prompt_count_mismatch(self):
        counter = rows("decode/step_counts")
        counter[0]["prefill_rows"] = "0"
        with self.assertRaises(ValueError):
            routing.whole_trace(counter, rows("decode/closed"), self.study["coverage"][0]["eligible_fraction"])


class PromptBoundary(unittest.TestCase):
    def test_fixed_share(self):
        detail = boundary.study()
        chosen = detail["optima"][-1]
        self.assertEqual(chosen["gpu_pct"], 20)
        self.assertEqual(chosen["gpu_us"], 298.48)
        self.assertEqual(chosen["native_us"], 1433.76)
        self.assertEqual(detail["external_macs"], 644245094400)
        self.assertAlmostEqual(detail["eight_bank_core_us"], 15728.64)
        self.assertAlmostEqual(chosen["external_us"], 299.8102983)
        self.assertGreater(detail["eight_bank_core_us"], chosen["native_us"] * 10)

    def test_invert_and_perturb(self):
        records = rows("prefill/mlp_calibration")
        cell = boundary.sweep(records)[4]
        for target in (1, 2, 4):
            f = boundary.rate_for_target(cell, target)
            self.assertAlmostEqual(boundary.sweep(records, baud=f)[4]["block_ratio"], target)
            self.assertLess(boundary.sweep(records, baud=f * 0.99)[4]["block_ratio"], target)
            self.assertGreater(boundary.sweep(records, baud=f * 1.01)[4]["block_ratio"], target)
        self.assertIsNone(boundary.rate_for_target(cell, 5))  # retained GPU exceeds the target
        self.assertIsNone(boundary.rate_for_target(cell, 1, link=10))  # transfers alone are too slow

    def test_missing_native_and_mixed_jobs(self):
        data = rows("prefill/mlp_calibration")
        with self.assertRaisesRegex(ValueError, "independent native"):
            boundary.sweep([r for r in data if r["gpu_share"] != "native"])
        next(r for r in data if r["M"] == "2048")["job"] = "other"
        with self.assertRaisesRegex(ValueError, "one H200 job"):
            boundary.sweep(data)

    def test_nonphysical_inputs(self):
        for bad in (-1, 0, float("nan"), float("inf")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                boundary.sweep(rows("prefill/mlp_calibration"), link=bad)
            with self.subTest(value=bad), self.assertRaises(ValueError):
                routing.gate_budget(1, store_tb_s=bad)


class SeparateEntryPoints(unittest.TestCase):
    def test_decode_calibration_is_not_capture(self):
        with redirect_stdout(StringIO()) as out:
            decode_main(["--rows", "1", "15", "17"])
        header, *values = out.getvalue().split("Selected uses even layers.")[0].splitlines()[2:]
        self.assertIn("Captured", header)
        self.assertEqual([v.split()[-2:] for v in values], [["yes", "yes"], ["no", "no"], ["yes", "no"]])
        self.assertIn("94.45", values[-1])

    def test_non_gate_projection(self):
        with redirect_stdout(StringIO()) as out:
            decode_main(["--group", "qkv_proj", "--rows", "1"])
        self.assertIn("qkv_proj", out.getvalue())
        self.assertNotIn("Endpoint incl.", out.getvalue())

    def test_isolated_block_threshold(self):
        with redirect_stdout(StringIO()) as out:
            prefill_main(["--rows", "2048", "--share", "20", "--baud", "5", "5.03"])
        for value in ["1.9912x", "2.0016x", "5.026 GBd"]:
            self.assertIn(value, out.getvalue())

    def test_whole_mlp_returns_without_a_gpu_sum(self):
        with redirect_stdout(StringIO()) as out:
            prefill_main(["--rows", "2048", "--share", "0"])
        self.assertNotIn("final add", out.getvalue())
        self.assertIn("before copying", out.getvalue())

    def test_link_can_preclude_speedup(self):
        with redirect_stdout(StringIO()) as out:
            prefill_main(["--rows", "2048", "--link", "10"])
        self.assertIn("1x block target: unreachable", out.getvalue())

    def test_bad_arguments(self):
        cases = [(decode_main, ["--group", "qkv_proj"]), (decode_main, ["--rows", "0"]),
                 (decode_main, ["--rows", "17", "--out", "unused"]),
                 (prefill_main, ["--share", "50"]), (prefill_main, ["--rows", "64"]),
                 (prefill_main, ["--rows", "128", "--baud", "nan"]),
                 (prefill_main, ["--rows", "128", "--share", "100"]),
                 (prefill_main, ["--rows", "128", "--link", "-2"])]
        for cli, args in cases:
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as err:
                cli(args)
            self.assertEqual(err.exception.code, 2)

    def test_figures_and_scopes(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            folder = Path(tmp)
            for track, studies, charts in (("decode", DECODE, ["roofline", "decode", "dispatch"]),
                                           ("prefill", PREFILL, ["prefill", "quality", "boundary"])):
                run(studies, folder / track, track)
                outputs = loads((folder / track / f"{track}.json").read_text(encoding="utf8"))
                self.assertEqual(set(outputs), set(studies))
                for name in charts:
                    generated = folder / track / f"{name}.svg"
                    doc = Path(__file__).resolve().parents[1] / "docs" / generated.name
                    self.assertEqual(generated.read_bytes(), doc.read_bytes())
            self.assertFalse((folder / "decode/replay.html").exists())
            self.assertTrue((folder / "prefill/replay.html").exists())
