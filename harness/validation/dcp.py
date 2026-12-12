"""Fit three standalone DCP primitives, then compare complete native calls."""

import argparse
import json
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.parallel.dcp import predict
from harness.validation.evidence import matches_forecast
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import fit, ROOT

RAW = ROOT / "data/raw/b200/cp"
LOCK = ROOT / "reports/b200/cp/dcp_frozen.json"


def build():
    file = RAW / "dcp_probes.json"
    rows = json.loads(file.read_text())["rows"]
    x = [[1, r["tokens"] * r["heads"] * (2 * r["value_dim"] + 4)] for r in rows]
    stages = {
        k: fit(x, [median(r["samples_us"][k]) for r in rows])
        for k in ("pack", "exchange", "combine")
    }
    body = dict(kind="dcp_a2a", stages=stages, source=sha(file))
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for b in (2, 8, 32, 64, 128):
        for h in (8, 32):
            for d in (128, 512):
                s = dict(tokens=b, heads=h, value_dim=d)
                cases.append(dict(s, prediction=predict(s)))
    return dict(cases=cases, model_sha256=sha(ROOT / "attention_sim/paths/parallel/dcp.py"))


def score(lock=LOCK, raw=RAW / "dcp_holdout.json", freeze_fn=freeze):
    f = json.loads(lock.read_text())
    obs = json.loads(raw.read_text())
    if not matches_forecast(f, freeze_fn()) or obs["lock_sha256"] != sha(lock):
        raise ValueError("forecast mismatch")
    rows = []
    for c, o in zip(f["cases"], obs["rows"], strict=True):
        shape = {k: c[k] for k in ("tokens", "heads", "value_dim")}
        if any(v != o[k] for k, v in shape.items()):
            raise ValueError("unpaired DCP observation")
        rows.append(
            dict(
                shape,
                actual_us=median(o["samples_us"]["run"]),
                predicted_us=c["prediction"]["latency_us"],
            )
        )
    return summary(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("build", "freeze", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(a.out, {"build": build, "freeze": freeze, "score": score}[a.action]())
