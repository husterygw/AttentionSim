import json
import unittest
from pathlib import Path
from attention_sim.problem import Problem
from attention_sim.hardware.loader import load
from attention_sim.solvers.event_sim import predict
from attention_sim.state.snapshot import Snapshot


class PagedExamples(unittest.TestCase):
    def test_shared_writable_tail(self):
        spec = dict(
            layout="paged",
            page_size=4,
            q_heads=2,
            kv_heads=1,
            qk_dim=128,
            requests=[
                dict(id=s, query_tokens=1, past_tokens=3, pages=["same"])
                for s in ("a", "b")
            ],
        )
        with self.assertRaisesRegex(ValueError, "copy-on-write"):
            Problem.parse(spec)

    def test_ragged_paged_and_split(self):
        root = Path(__file__).parents[2]
        for spec in json.loads((root / "configs/suites/paged.json").read_text())[
            "holdout"
        ]:
            p = Problem.parse(spec)
            snapshot = Snapshot.before_core(p.requests, p.page_size)
            self.assertEqual(
                sum(snapshot.visible.values()) - sum(snapshot.committed.values()),
                sum(r.query for r in p.requests),
            )
            r = predict(p, load(), True)
            self.assertEqual(r["route"], "simt_paged")
            self.assertEqual(r["trace"][-1]["end_us"], r["latency_us"])
            self.assertGreater(r["accounting"]["partial_workspace_bytes"], 0)
