"""Confirm the all-to-all payload service on different DCP head geometries."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.parallel.dcp_exchange import predict
from harness.native import persist, sha
from harness.validation import dcp

ROOT = dcp.ROOT
LOCK = ROOT / "reports/b200/cp/exchange_frozen.json"


def build():
    source = dcp.RAW / "dcp_probes.json"
    rows = json.loads(source.read_text())["rows"]
    points = sorted(
        (
            r["tokens"] * r["heads"] * (2 * r["value_dim"] + 4),
            median(r["samples_us"]["exchange"]),
        )
        for r in rows
    )
    # Three equal-count payload bands. The service curve is shared by all
    # head geometries at the measured rank count and link topology.
    bands = (points[:5], points[5:-5], points[-5:])
    samples = [
        [median(x for x, y in band), median(y for x, y in band)] for band in bands
    ]
    body = dict(kind="two_rank_a2a_payload", samples=samples, source=sha(source))
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for b in (3, 12, 23, 48, 96):
        for h in (6, 24):
            for d in (128, 512):
                s = dict(tokens=b, heads=h, value_dim=d)
                cases.append(dict(s, prediction=predict(s)))
    return dict(
        cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/parallel/dcp_exchange.py")
    )


def score():
    return dcp.score(LOCK, dcp.RAW / "exchange_holdout.json", freeze)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "freeze", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(a.out, {"build": build, "freeze": freeze, "score": score}[a.action]())
