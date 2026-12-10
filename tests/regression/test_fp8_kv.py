import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from attention_sim.runtime import predict
from attention_sim.problem import from_shape
from harness.suites.fp8_suite import generate
from harness.validation.fp8_validation import build, score

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "configs/suites/precision/b200_fp8.json"
RAW = ROOT / "data/raw/b200"


class PairedKV(unittest.TestCase):
    def test_shape_selection(self):
        suite = json.loads(SUITE.read_text())
        self.assertEqual(suite, generate(ROOT))
        all_cases = suite["diagnostic"] + suite["holdout"]
        self.assertEqual(len({tuple(c["shape"]) for c in all_cases}), 140)
        for phase in ("context", "generation"):
            self.assertEqual(sum(c["phase"] == phase for c in suite["holdout"]), 64)
            self.assertEqual(sum(c["phase"] == phase for c in suite["diagnostic"]), 6)

    def test_cpu_entry_and_boundaries(self):
        spec = from_shape([1, 32, 8, 1, 4095])
        original = predict(spec)
        self.assertEqual(original, predict(dict(spec, kv_dtype="bf16")))
        low = predict(dict(spec, kv_dtype="fp8_e4m3"), sm_budget=8)
        self.assertEqual(low["status"], "estimated")
        self.assertEqual(low["kv_unique_bytes"] * 2, original["kv_unique_bytes"])
        self.assertEqual(low["combined_us"], low["update_us"] + low["core_us"])
        self.assertGreater(low["service_us"]["quant_q"], 0)
        self.assertIn("schedule_comparison", low)
        self.assertEqual(
            predict(dict(spec, kv_dtype="fp8", cache="cold"))["status"], "unsupported"
        )
        with self.assertRaises(ValueError):
            predict(dict(spec, kv_dtype="fp8_e5m2"))

    def test_frozen_replay(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "profile.json"
            build(RAW, path)
            self.assertEqual(
                path.read_bytes(),
                (ROOT / "data/profiles/b200/fp8_kv.json").read_bytes(),
            )
            out = Path(d) / "score.json"
            score(
                SUITE,
                ROOT / "reports/b200/vllm/fp8_frozen.json",
                RAW / "fp8_holdout.json",
                out,
                path,
            )
            self.assertEqual(
                json.loads(out.read_text()),
                json.loads((ROOT / "reports/b200/vllm/fp8_score.json").read_text()),
            )
