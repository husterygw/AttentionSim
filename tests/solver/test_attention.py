import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from attention_sim.ir.lowering import lower
from attention_sim.problem import Problem, from_shape
from attention_sim.hardware.loader import load
from attention_sim.solvers.event_sim import flow, predict
from benchmarks.reference.dense import evaluate, merge


class AttentionTest(unittest.TestCase):
    def test_visibility_and_tile_padding(self):
        for q in (1, 2, 17, 257):
            for past in (0, 7, 129):
                for window in (None, 1, 15):
                    p = Problem.parse(
                        dict(from_shape([2, 8, 2, q, past]), window=window)
                    )
                    tiles, work = lower(p)
                    expected = sum(
                        1
                        for i in range(q)
                        for k in range(past + q)
                        if k <= past + i and (not window or k > past + i - window)
                    )
                    self.assertEqual(work["valid_pairs"], expected * 16)
                    self.assertGreaterEqual(work["issued_flops"], work["logical_flops"])
                    self.assertTrue(all(t.start < t.stop for t in tiles))

    def test_sharing_and_independent_pages(self):
        spec = dict(from_shape([2, 4, 1, 1, 7]), layout="paged", page_size=4)
        separate = lower(Problem.parse(spec))[1]
        for r in spec["requests"]:
            r["pages"] = ["prefix", r["id"]]
        shared = lower(Problem.parse(spec))[1]
        self.assertEqual(
            separate["visible_unique_kv_bytes"] - shared["visible_unique_kv_bytes"],
            4 * 512,
        )
        self.assertEqual(separate["kv_requested_bytes"], shared["kv_requested_bytes"])
        self.assertEqual(
            separate["allocated_kv_bytes"] - shared["allocated_kv_bytes"], 4 * 512
        )

    def test_stable_online_state(self):
        rng = np.random.default_rng(9)
        q, k, v = (
            rng.normal(size=s).astype("f")
            for s in [(7, 8, 32), (36, 2, 32), (36, 2, 64)]
        )
        for w in (None, 1, 5):
            for split in (1, 2, 16):
                base = evaluate(q * 30, k * 30, v, 29, w)
                tiled = evaluate(q * 30, k * 30, v, 29, w, block=3, splits=split)
                np.testing.assert_allclose(tiled, base, atol=1e-11)
        self.assertEqual(merge((-np.inf, 0, 0), (4, 1, 2)), (4, 1, 2))

    def test_invalid_problem(self):
        base = from_shape([1, 8, 2, 1, 7])
        for kw in (
            dict(q_heads=9),
            dict(precision="fp8"),
            dict(boundary="step"),
            dict(requests=[]),
            dict(split_kv=0),
        ):
            with self.assertRaises(ValueError):
                Problem.parse(dict(base, **kw))

    def test_trace(self):
        t, events = flow(2.0, 1.0, 1.3, 8, True, 0.3)
        self.assertEqual(t, flow(2.0, 1.0, 1.3, 8, False, 0.3)[0])

        def event(i, op):
            return next(e for e in events if e["op"] == op and e["k_tile"] == i)

        for i in range(8):
            q = event(i, "load_QK_handoff")
            s = event(i, "online_update")
            v = event(i, "PV_accumulate")
            self.assertLessEqual(q["end_us"], s["start_us"])
            self.assertLessEqual(s["end_us"], v["start_us"])
            if i > 1:
                self.assertGreaterEqual(
                    q["start_us"], event(i - 2, "PV_accumulate")["end_us"]
                )

    def test_published(self):
        profile = load()
        for name in ("gqa_prefill", "gqa_decode"):
            problem = Problem.parse(
                json.loads(
                    (
                        Path(__file__).parents[2] / "configs/cases" / (name + ".json")
                    ).read_text()
                )
            )
            a = predict(problem, profile, True)
            self.assertAlmostEqual(
                a["latency_us"], max(e["end_us"] for e in a["trace"])
            )
            self.assertEqual(a["latency_us"], predict(problem, profile)["latency_us"])
            self.assertEqual(
                predict(replace(problem, dim=17), profile)["status"], "unsupported"
            )

    def test_profile_integrity(self):
        p = load()
        p["device"] = "b300"
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "broken.json"
            file.write_text(json.dumps(p))
            with self.assertRaises(ValueError):
                load(file)
