"""Include negative controls. A broken pair must fail even when the ratio looks plausible."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit import decode, device, layer, prefill, quality, systems
from runtime.swe_action_compare import actions
from audit.common import rows, verify
from runtime.prefill import tp_service


class Integrity(unittest.TestCase):
    def test_inputs(self):
        self.assertGreater(verify(), 0)

    def test_tampering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir()
            file = data / "table.csv"
            file.write_bytes(b"rate\n1")
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            (root / "checksums.sha256").write_text(f"{digest}  data/table.csv\n")
            self.assertEqual(verify(root), 1)
            file.write_bytes(b"rate\n2")
            with self.assertRaisesRegex(ValueError, "Changed input"):
                verify(root)


class Decode(unittest.TestCase):
    def test_gate(self):
        mask = decode.compile_mask(rows("decode/admission"), rows("decode/candidate"))
        self.assertEqual(mask["reasons"], {"calibration": 3, "error": 43, "sram": 2, "route": 144})
        self.assertEqual(mask["kept"], {"o_proj": 37, "gate_up_proj": 44, "down_proj": 63})
        self.assertAlmostEqual(mask["saved_us"], 1770.285)
        slow = [r for r in rows("decode/admission") if r["resolved_symbol_GBd"] == "4"]
        self.assertEqual([(r["layer"], r["group"]) for r in slow], [("57", "gate_up_proj")])
        self.assertEqual(decode.screen(dict(slow[0], extra_L57_worst_twelve_pct="2.001")), "error")

    def test_replay(self):
        result = decode.study()
        self.assertEqual(len(result["pairs"]), 54)
        self.assertAlmostEqual(result["rtx_ms"]["parallel_wait"], 15.054, places=3)
        self.assertAlmostEqual(result["mnats"]["adc8"]/result["mnats"]["fp8"], 0.48240422)
        recovered = [a["recovered"] for a in result["ports"] if a["workload"] == "swe" and a["C"] == 1]
        self.assertTrue(len(recovered) == 2 and all(abs(t-0.972) < 0.001 for t in recovered))

    def test_wrong_trace(self):
        for key in ("identities_sha256", "kv_bytes", "tokens", "trace_hash"):
            raw = rows("decode/h200")
            raw[0][key] = "different"
            with self.assertRaisesRegex(ValueError, "Mismatch in " + key):
                decode.server_pairs(raw)


class Prefill(unittest.TestCase):
    def test_grid(self):
        result = prefill.study()
        self.assertEqual(len(result["cells"]), 12)
        self.assertEqual(len(rows("prefill/jobs")), 90)
        cell, = [x for x in result["cells"] if (x["model"], x["C"], x["workload"]) == ("32B", 32, "agentx")]
        self.assertEqual(cell["output_tokens"], 85108)
        self.assertAlmostEqual(cell["speed"], 70.556/28.362)
        self.assertAlmostEqual(cell["vs_split"], 1-233917.9/477014.9)

    def test_duplicate(self):
        raw = rows("prefill/jobs")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prefill.compare(raw + raw[:1])

    def test_mismatched_prompt_count(self):
        raw = rows("prefill/jobs")
        raw[0]["prompt_tokens"] = "1"
        with self.assertRaisesRegex(ValueError, "prompt_tokens"):
            prefill.compare(raw)

    def test_zero_and_one_return(self):
        p = tp_service.params("o15s")
        self.assertEqual(tp_service.mlp_block_parts(p, 2048, 5120, 0), (0, 0, 0))
        a, b = prefill.layer()["calls"], prefill.layer(link=900)["calls"]
        self.assertAlmostEqual(a["gate_up_proj"]["link_out"], 10*a["mlp_block"]["link_out"])
        self.assertAlmostEqual(a["mlp_block"]["link_out"], 2*b["mlp_block"]["link_out"])
        self.assertEqual(a["gate_up_proj"]["core"], b["gate_up_proj"]["core"])
        self.assertLess(a["mlp_block"]["total"], a["gate_up_proj"]["total"])

    def test_layer_ceiling(self):
        records = layer.study()["cases"]
        for row in records:
            if row["phase"] == "decode":
                self.assertEqual(row["binding"], "store")
            elif row["baud"] == 170:
                self.assertEqual(row["binding"], "logic")
            else:
                self.assertEqual(row["binding"], "mm")
        value = layer.estimate("32B", 2048, 65536, 1)
        self.assertAlmostEqual(value["layer_us"], 1109.3, places=1)
        self.assertGreater(value["attn_us"], value["lin_us"])

    def test_head_transfer(self):
        p = tp_service.params("o15s")
        qkv = tp_service.head_qkv_parts(p, 2048, 5120, 8, 8, 128)
        transfer = 2 * 2048 * (5120 + 2*8*128) / p["link_bw"]
        self.assertAlmostEqual(qkv[0], p["sync"] + transfer + max(qkv[1], qkv[2]/p["store_bw"]))
        self.assertEqual(tp_service.attn_parts(p, [(2048, 0)], 0, 8, 128), (0, 0, 0))


class QualityAndPower(unittest.TestCase):
    def test_argument_order(self):
        left = '<tool_call>{"name":"lookup","arguments":{"row":3,"x":4}}</tool_call>'
        right = '<tool_call>{"arguments":{"x":4,"row":3},"name":"lookup"}</tool_call>'
        self.assertEqual(actions(left), actions(right))
        self.assertNotEqual(actions(left), actions(right.replace("4", "5")))
        self.assertEqual(actions("no tool"), ())

    def test_margin_is_strict(self):
        raw = rows("quality/actions_8b")
        next(x for x in raw if x["run"] == "rtp170" and x["metric"] == "same_action")["diff_lo"] = "-0.03"
        self.assertFalse(quality.actions(raw, "8B")[0]["clears_margin"])

    def test_action_pairs(self):
        res = quality.study()
        self.assertEqual([r["run"] for r in res["actions"] if r["clears_margin"]], ["rtp170"]*2)
        self.assertEqual(res["holm"], 0)
        self.assertEqual(res["ifeval"][0]["reference_passes"], "454")

    def test_budget(self):
        result = device.study()
        self.assertEqual(result["ranges"]["gu"], 24)
        self.assertGreater(result["adc_budget"]["7.43"]["gu"], 5)
        for entry in result["clocks"]:
            if entry["enob"] == 7.43:
                self.assertIsNone(entry["strict"])
            else:
                self.assertLess(entry["strict"], entry["average"])

    def test_tag_choice_independent_of_input_order(self):
        raw = rows("systems/scenarios")
        a = systems.select(raw)
        self.assertEqual(a, systems.select(list(reversed(raw))))
        self.assertEqual(a["S4", "32b", "agentx", "32", "base"]["tag"], "m2s1y")
        self.assertEqual(a["S3c153", "32b", "agentx", "32", "base"]["J_per_tok_h200_dec_meas"], "72.6157")
