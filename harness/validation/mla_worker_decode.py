"""Publish the worker decode primitive profile and freeze its independent panel."""

import argparse
import json
from pathlib import Path

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.mla.worker_services import PROFILE
from harness.calibration.mla_worker_decode import build
from harness.native import persist
from harness.suites.mla_worker_decode import DECODE_PANEL
from harness.validation.mla_eval import verified
from harness.validation.mla_worker_module import (
    FORECAST,
    OBSERVATIONS,
    RAW,
    REPORTS,
    ROOT,
    combine,
    frozen_prediction,
    score,
)

PRIMITIVES = RAW / "worker_decode_primitives.json"
DECODE_LOCK = REPORTS / "worker_decode_frozen.json"
DECODE_OBS = RAW / "worker_decode_holdout.json.gz"
DECODE_SCORE = REPORTS / "worker_decode_score.json"


def calibrate(work):
    raw = {"vllm": "0.32.0", "device": "NVIDIA B200"}
    for key, name in (
        ("warm_core", "core"),
        ("conditioned_core", "cold-core"),
        ("projection", "proj-siblings"),
    ):
        raw[key] = [
            json.loads(f.read_text()) for f in sorted((work / name).glob("*.json"))
        ]
    if (
        len(raw["warm_core"]),
        len(raw["conditioned_core"]),
        len(raw["projection"]),
    ) != (204, 204, 24):
        raise ValueError("incomplete decode primitives")
    persist(PRIMITIVES, dict(raw, id=digest(raw)))
    persist(ROOT / "data/profiles/b200" / PROFILE, build(PRIMITIVES))


def freeze():
    suite = verified(DECODE_PANEL)
    rows = suite["rows"]
    results = [frozen_prediction(c, refined_decode=True) for c in rows]
    lock = {
        "rows": rows,
        "suite_id": suite["id"],
        "forecast_us": [r["latency_us"] for r in results],
        "profile_id": results[0]["profile_id"],
        "decode_profile_id": read_profile(PROFILE)["id"],
    }
    persist(DECODE_LOCK, dict(lock, id=digest(lock)))


def holdout_score():
    return score(DECODE_LOCK, DECODE_OBS)


def regression_score():
    return score(FORECAST, OBSERVATIONS, regression=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("calibrate", "freeze", "score"))
    p.add_argument("--work", type=Path)
    a = p.parse_args()
    if a.action == "calibrate":
        calibrate(a.work)
    elif a.action == "freeze":
        freeze()
    else:
        combine(a.work, DECODE_LOCK, DECODE_OBS)
        persist(DECODE_SCORE, holdout_score())
        persist(REPORTS / "worker_decode_regression_score.json", regression_score())


if __name__ == "__main__":
    main()
