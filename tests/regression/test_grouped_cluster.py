import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from attention_sim.problem import from_shape
from attention_sim.runtime import predict
from harness.calibration.grouped_cluster_profile import build
from harness.suites.grouped_cluster_suite import generate
from harness.validation.grouped_cluster_eval import forecasts
from harness.frozen import check_forecast

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "configs/suites/cluster/grouped_suite.json"


class GroupedCluster(unittest.TestCase):
    def test_profile_and_freeze(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            build(ROOT / "data/raw/b200/grouped_merge.csv.gz", path)
            self.assertEqual(
                path.read_bytes(),
                (ROOT / "data/profiles/b200/grouped_merge.json").read_bytes(),
            )
        self.assertEqual(generate(ROOT), json.loads(SUITE.read_text()))
        check_forecast(
            ROOT / "reports/b200/vllm/grouped_frozen.json", forecasts(SUITE), ("solvers",)
        )

    def test_mqa_regression_and_budget(self):
        shape = [32, 32, 1, 1, 8191]
        for dtype in ("bf16", "fp8"):
            result = predict(dict(from_shape(shape), kv_dtype=dtype), sm_budget=32)
            cfg = result["merge_config"]
            self.assertEqual(
                (cfg["groups"], cfg["heads_per_group"], cfg["splits"]), (32, 32, 4)
            )
            self.assertEqual(cfg["resource"], "512x200984")
            self.assertEqual(result["latency_us"], result["core_us"])
            self.assertAlmostEqual(
                result["combined_us"], result["core_us"] + result["update_us"]
            )
            self.assertEqual(result["schedule_comparison"]["predicted_splits"], 1)
            self.assertLess(result["service_us"]["reduction"], 5.0)
