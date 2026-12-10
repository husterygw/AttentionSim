import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from attention_sim.hardware.loader import load
from attention_sim.problem import Problem, from_shape
from attention_sim.paths.sm100 import predict_runtime, runtime_profile, estimate
from harness.calibration.vllm_wave_profile import from_training
from attention_sim.hardware.loader import read_profile
from harness.calibration.vllm_profile import build
from harness.validation.vllm_score import score
from harness.native import sha

ROOT = Path(__file__).resolve().parents[2]


class VllmEvidence(unittest.TestCase):
    def test_locked_workloads(self):
        suite = json.loads((ROOT / "configs/suites/vllm_b200.json").read_text())
        diagnostic = {tuple(r["shape"]) for r in suite["diagnostic"]}
        self.assertEqual(len(suite["diagnostic"]), 35)
        for phase in ("context", "generation"):
            rows = [r for r in suite["holdout"] if r["phase"] == phase]
            self.assertEqual(len(rows), 48)
            self.assertFalse(diagnostic & {tuple(r["shape"]) for r in rows})

    def test_profile_rebuild(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "profile.json"
            build(ROOT / "data/raw/b200", out)
            self.assertEqual(runtime_profile(out), read_profile("vllm.json"))
            self.assertEqual(from_training(ROOT / "data/raw/b200"), runtime_profile())
        self.assertFalse(
            any(
                "holdout" in f or "diagnostic" in f
                for f in runtime_profile()["sources"]
            )
        )

    def test_paired_blind_comparison(self):
        suite = ROOT / "configs/suites/vllm_waves.json"
        obj = json.loads(suite.read_text())
        previous = json.loads((ROOT / "configs/suites/vllm_b200.json").read_text())
        old = {
            tuple(r["shape"])
            for r in previous["diagnostic"] + previous["holdout"] + obj["diagnostic"]
        }
        new = {tuple(r["shape"]) for r in obj["holdout"]}
        self.assertEqual(len(new), 128)
        self.assertFalse(old & new)
        result = score(
            suite,
            ROOT / "reports/b200/vllm/vllm_waves_frozen.json",
            ROOT / "data/raw/b200/wave_holdout.json",
        )
        self.assertEqual(
            result,
            json.loads(
                (ROOT / "reports/b200/vllm/vllm_waves_frozen_score.json").read_text()
            ),
        )

    def test_split_evidence(self):
        frozen = ROOT / "reports/b200/vllm/vllm_wave_split_frozen.json"
        lock = json.loads(frozen.read_text())
        raw = json.loads((ROOT / "data/raw/b200/wave_split.json").read_text())
        self.assertEqual(raw["frozen_sha256"], sha(frozen))
        self.assertEqual(lock["profile_id"], runtime_profile()["id"])
        self.assertEqual(len(raw["rows"]), len(lock["rows"]))
        self.assertEqual(len(raw["pairs"]) * 2, len(raw["rows"]))
        for pred, obs in zip(lock["rows"], raw["rows"]):
            self.assertTrue(all(obs[k] == v for k, v in pred.items()))
            self.assertTrue(obs["verified"])
            self.assertEqual(obs["split"], obs["observed_split"])
        for idx, pair in enumerate(raw["pairs"]):
            a, b = raw["rows"][2 * idx : 2 * idx + 2]
            self.assertEqual(a["shape"], b["shape"])
            self.assertEqual(
                pair["eligible"], a["observed_split"] != b["observed_split"]
            )
            self.assertEqual(
                pair["correct"],
                (b["us"] - a["us"]) * (b["predicted_us"] - a["predicted_us"]) > 0,
            )
        self.assertGreaterEqual(
            sum(p["eligible"] and p["purpose"] == "evaluation" for p in raw["pairs"]),
            24,
        )

    def test_launch_geometry(self):
        base = load()
        profile = runtime_profile()
        s = [1, 16, 1, 1, 49151]
        low = estimate(s, 0, base, profile, 32)
        high = estimate(s, 0, base, profile, 148)
        self.assertEqual((low["splits"], high["splits"]), (32, 96))
        self.assertEqual(estimate(s, 128, base, profile)["splits"], 1)
        self.assertGreater(high["combined_us"], high["core_us"])
        with self.assertRaises(ValueError):
            estimate(s, 0, base, profile, 149)
        p = Problem.parse(
            dict(from_shape(s), cache="cold", layout="paged", page_size=64)
        )
        self.assertEqual(predict_runtime(p, base, profile)["status"], "unsupported")

    def test_identical_short_operands(self):
        rows = json.loads((ROOT / "data/raw/b200/vllm_diagnostic.json").read_text())[
            "rows"
        ]
        paired = [r for r in rows if "cutlass" in r["correctness"]["outputs"]]
        self.assertEqual(len(paired), 2)
        for r in paired:
            c = r["correctness"]
            self.assertEqual(c["checked_tokens"], r["shape"][0])
            self.assertTrue(
                c["outputs"]["cutlass"]["passed"] and c["outputs"]["vllm"]["passed"]
            )
            self.assertGreater(
                c["outputs"]["native_vs_native_reference"]["max_abs"], 0.01
            )
