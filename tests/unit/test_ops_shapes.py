import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from attention_sim.problem import Problem
from harness.native import sha
from harness.ops_shapes import DEFAULT_CATALOG, key, problem, read, route, sample

ROOT = Path(__file__).resolve().parents[2]


class OpsShapesTests(unittest.TestCase):
    def test_catalog_preserves_source_counts(self):
        manifest = json.loads((ROOT / "reports/b200/fixed/ops_shapes.json").read_text())
        self.assertEqual(sha(DEFAULT_CATALOG), manifest["catalog_sha256"])
        counts = Counter()
        kinds = Counter()
        devices = manifest["per_device_unique"].keys()
        for r in read(DEFAULT_CATALOG):
            kinds[route(r)] += 1
            for gpu in devices:
                counts[gpu, r["phase"]] += r[gpu]
        self.assertEqual(kinds, manifest["by_route"])
        for s in manifest["source_files"]:
            self.assertEqual(counts[s["hardware"], s["phase"]], s["rows"])
        self.assertEqual(sum(counts.values()), manifest["source_rows"])

    def test_step_and_window(self):
        r = dict(
            phase="generation",
            attention_dtype="bfloat16",
            kv_dtype="bfloat16",
            batch=2,
            q_heads=8,
            kv_heads=2,
            qk_dim=128,
            query=1,
            past=255,
            window=128,
        )
        p = Problem.parse(problem(r))
        self.assertEqual(p.visible(p.requests[0], 0), (128, 256))
        self.assertEqual((p.layout, p.page_size), ("paged", 64))
        self.assertEqual(len(p.requests), 2)
        self.assertEqual(route(dict(r, window=0)), "cutlass_decode")
        for delta in (dict(qk_dim=256), dict(kv_dtype="fp8")):
            with self.assertRaisesRegex(ValueError, "unsupported"):
                problem(dict(r, **delta))
        with self.assertRaisesRegex(ValueError, "isl/step"):
            key(
                (
                    "generation_attention",
                    1,
                    8,
                    2,
                    128,
                    2,
                    255,
                    0,
                    "bfloat16",
                    "bfloat16",
                    1,
                    "NVIDIA B200",
                    "VLLM",
                    "0.24.0",
                ),
                "generation",
                dict(
                    device="NVIDIA B200",
                    runtime=dict(framework="vllm", version="0.24.0"),
                ),
            )

    def test_deterministic_selection(self):
        with TemporaryDirectory() as d:
            output = Path(d) / "sample.json"
            sample(DEFAULT_CATALOG, output)
            self.assertEqual(
                output.read_bytes(),
                (ROOT / "configs/suites/ops_b200.json").read_bytes(),
            )
