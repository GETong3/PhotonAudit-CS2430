"""Negative controls for new runs. None of these tests needs a GPU or a model."""
import json
from pathlib import Path
import tempfile
import unittest

from audit import energy, layer, prefill
from audit.common import rows
from experiments.prefill import BASIC, EXTENDED, steps, check_cells, check_hopper
from runtime import swe_action_compare as action


class ReplayTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_agentx(self):
        path = self.root
        jobs = list(steps(path, path, path, 7, "32:4:1", path, True))
        servers = [(env, cmd) for env, cmd, _ in jobs if env]
        self.assertEqual(len(EXTENDED), len(servers))
        for tag, (env, cmd) in zip(EXTENDED, servers):
            self.assertEqual(Path(env["PA_RESULT_DIR"]).name, tag)
            self.assertEqual(cmd[cmd.index("--kv-bytes")+1], str(64 * 2**30))
            self.assertIn("131072", cmd)
            self.assertIn("--agentx-dir", cmd)
        self.assertEqual(servers[2][0]["PA_TP_SPLIT"], "0")
        self.assertEqual(servers[5][0]["PA_TP_HEADS"], "0")
        self.assertEqual(servers[0][0]["VLLM_PLUGINS"], "no_custom_plugin")

    def test_swe(self):
        jobs = list(steps(self.root, self.root, self.root, 1))
        servers = [(env, cmd) for env, cmd, _ in jobs if env]
        self.assertEqual([env["PA_TP_MODE"] for env, cmd in servers], list(BASIC))
        for env, cmd in servers:
            self.assertNotIn("--agentx-dir", cmd)
            self.assertIn(str(48 * 2**30), cmd)
            self.assertIn("24576", cmd)

    def test_device_and_kernel(self):
        f = self.root / "calib" / "calib_gpu.tsv"
        f.parent.mkdir()
        for name, kernel in [("A100", "fp8_cutlass"), ("H200", "bf16")]:
            f.write_text(f"# gpu=NVIDIA {name} kernel={kernel}\n")
            with self.assertRaises(RuntimeError):
                check_hopper(self.root)
        f.write_text("# gpu=NVIDIA H200 kernel=fp8_cutlass\n")
        check_hopper(self.root)
        self.assertIn("H200", (self.root / "gpu.csv").read_text())

    def test_trace_pairing(self):
        record = dict(requests=16, trace_hash="abc", prompt_tokens=210, output_tokens=34, dry=False)
        for arm in BASIC:
            path = self.root / arm / "swe_c1_k16_s6.json"
            path.parent.mkdir()
            path.write_text(json.dumps(record))
        for key, value in [("output_tokens", 32), ("trace_hash", "xyz"), ("dry", True)]:
            path.write_text(json.dumps({**record, key: value}))
            with self.assertRaises(RuntimeError):
                check_cells(self.root, "1:16:6", "swe", BASIC)
        path.write_text(json.dumps(record))
        check_cells(self.root, "1:16:6", "swe", BASIC)
        self.assertTrue((self.root / "paired.json").is_file())

    def test_tool_calls(self):
        run = self.root / "generation.jsonl"
        record = {"idx": 0, "text": '<tool_call>{"name":"sh","arguments":{"command":" "}}</tool_call>'}
        run.write_text(json.dumps(record))
        loaded = action.load(run)
        self.assertEqual(loaded[0][0][2], "")
        with self.assertRaises(ValueError):
            action.load(run, "session")
        run.write_text((json.dumps(record) + "\n") * 2)
        with self.assertRaises(ValueError):
            action.load(run)
        with self.assertRaises(ValueError):
            action.check_pairs(loaded, {0: 1}, {"short": {}})
        with self.assertRaises(ValueError):
            action.check_pairs(loaded, {1: 1}, {"full": loaded})

    def test_named_service(self):
        self.assertAlmostEqual(prefill.layer(engine="o40s")["layer_mlpblock"], 484.1623, places=3)
        self.assertAlmostEqual(prefill.layer(engine="o40s", baud=15.3)["layer_mlpblock"],
                               prefill.layer()["layer_mlpblock"])

    def test_digital_cost(self):
        for name in ("DIG", "DIGDP"):
            v = layer.estimate("32B", 2048, 65536, 1, electronic=name)
            self.assertGreater(min(v["lin_us"], v["attn_us"]), 0)
            self.assertAlmostEqual(v["lin_us"] + v["attn_us"], v["mm_us"])

    def test_power_regeneration(self):
        power = rows("prefill/power")
        active = next(r for r in power if r["mode_id"].startswith("headg"))
        active["sys_J_per_tok_busy"] = active["gpu_J_per_tok"]
        with self.assertRaises(ValueError):
            energy.prefill_energy(power, rows("prefill/jobs"))
