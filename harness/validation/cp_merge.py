"""Rebuild the two-rank primitive model and score the separately frozen compound."""

import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
from attention_sim.hardware.loader import digest
from attention_sim.paths.parallel.cp import predict
from harness.native import persist, sha
from harness.scoring import summary

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/b200/cp"
LOCK = ROOT / "reports/b200/cp/frozen.json"


def build(raw=RAW / "probes.json"):
    rows = json.loads(raw.read_text())["rows"]
    stages = {}
    for name in ("gather", "merge"):
        times = np.array([median(r["samples_us"][name]) for r in rows])
        features = np.array([[1, 4 * r["rows"] * (r["value_dim"] + 1)] for r in rows])
        a, b = np.linalg.lstsq(
            features / times[:, None], np.ones(len(rows)), rcond=None
        )[0]
        if min(a, b) <= 0:
            raise ValueError("unidentifiable CP primitive")
        stages[name] = dict(startup_us=float(a), us_per_payload_byte=float(b))
    body = dict(kind="nccl_two_rank_partial_merge", stages=stages, source=sha(raw))
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for d in (64, 128, 512):
        for n in (2, 8, 32, 128, 512, 1024, 2048, 3072):
            s = dict(
                family="context_parallel",
                boundary="partial_merge",
                rows=n,
                value_dim=d,
                ranks=2,
            )
            cases.append(dict(rows=n, value_dim=d, prediction=predict(s)))
    return dict(cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/parallel/cp.py"))


def score(lock=LOCK, raw=RAW / "holdout.json"):
    frozen = json.loads(lock.read_text())
    measured = json.loads(raw.read_text())
    if frozen != freeze() or measured["lock_sha256"] != sha(lock):
        raise ValueError("CP freeze mismatch")
    rows = []
    for c, r in zip(frozen["cases"], measured["rows"], strict=True):
        if (c["rows"], c["value_dim"]) != (r["rows"], r["value_dim"]):
            raise ValueError("CP case mismatch")
        rows.append(
            dict(
                rows=c["rows"],
                value_dim=c["value_dim"],
                predicted_us=c["prediction"]["latency_us"],
                actual_us=median(r["samples_us"]["full"]),
            )
        )
    return summary(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "freeze", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(a.out, {"build": build, "freeze": freeze, "score": score}[a.action]())
