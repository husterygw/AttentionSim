import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from attention_sim.problem import Problem, from_shape
from attention_sim.hardware import loader
from attention_sim.hardware.loader import load
from attention_sim.solvers.event_sim import predict
from harness.profile_builder import build
from harness.scoring import validate


class EvidenceTests(unittest.TestCase):
    def test_explicit_device_never_uses_the_b200_profile_as_a_fallback(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            module = root / "attention_sim/hardware/loader.py"
            source = root / "data/profiles"
            for device in ("b200", "h200"):
                (source / device).mkdir(parents=True, exist_ok=True)
            b200 = {"schema": 1, "device": "b200"}
            b200_path = source / "b200/profile.json"
            b200_path.write_text(json.dumps({**b200, "id": loader.digest(b200)}))
            with patch.object(loader, "__file__", str(module)):
                self.assertEqual(loader.load()["device"], "b200")
                with self.assertRaisesRegex(FileNotFoundError, "h200"):
                    loader.load(device="h200")
                with self.assertRaisesRegex(ValueError, "h200"):
                    loader.load(b200_path, device="h200")
                h200 = {"schema": 1, "device": "h200"}
                (source / "h200/profile.json").write_text(
                    json.dumps({**h200, "id": loader.digest(h200)})
                )
                self.assertEqual(loader.load(device="h200")["device"], "h200")

    def test_rebuild_and_replay_frozen_predictions(self):
        root = Path(__file__).resolve().parents[2]
        raw = root / "data/raw/b200"
        suites = root / "configs/suites"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            profile = build(raw, suites / "b200.json", path)
            self.assertEqual(profile["id"], load()["id"])
            self.assertFalse(
                {"final.json", "fixed.json", "backend.json", "split.json"}
                & profile["sources"].keys()
            )
            frozen = root / "reports/b200/fixed/final_predictions.json"
            report = validate(profile, raw, suites / "final.json", "final.json", frozen)
            self.assertEqual(
                report, json.loads((root / "reports/b200/fixed/final.json").read_text())
            )
            modified = json.loads(frozen.read_text())
            modified["rows"][0]["us"] += 1
            bad = Path(folder) / "changed.json"
            bad.write_text(json.dumps(modified))
            with self.assertRaisesRegex(ValueError, "frozen"):
                validate(profile, raw, suites / "final.json", "final.json", bad)

    def test_cold_fit_counts_prefix_once(self):
        p = Problem.parse(dict(from_shape([1, 128, 8, 512, 0]), cache="cold"))
        counts = predict(p, load())["accounting"]
        self.assertGreater(counts["ctas"], 148)
        self.assertEqual(
            counts["estimated_hbm_input_fill_bytes"], counts["visible_unique_kv_bytes"]
        )

    def test_split_workspace_and_gathers(self):
        p = Problem.parse(
            dict(from_shape([1, 8, 2, 1, 200]), layout="paged", split_kv=4)
        )
        r = predict(p, load())
        a = r["accounting"]
        self.assertEqual(a["issued_tensor_flops"], 0)
        self.assertGreaterEqual(a["issued_flops"], a["logical_flops"])
        self.assertEqual(a["page_table_request_bytes"], 4 * a["valid_pairs"])
        self.assertEqual(a["partial_workspace_bytes"], 8 * 4 * (128 + 2) * 4)
