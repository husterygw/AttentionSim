"""Freeze hidden-state-to-output predictions and score native B200 module holdouts."""

import argparse
from pathlib import Path
from statistics import median
import numpy as np

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.dsa import prefill_core as dsa_prefill_core
from attention_sim.paths.dsa.prefill_module import compose
from attention_sim.runtime import predict
from harness.calibration.dsa_prefill_module import build
from harness.native import persist
from harness.validation.dsa_prefill_core import LOCK as CORE_LOCK, problem
from harness.validation.dsa_prefill_indexer import RAW, REPORT, ROOT
from harness.validation.mla_eval import verified

PRIMITIVES = RAW / "prefill_module_primitives.json"
LOCK = REPORT / "prefill_module_frozen.json"
ACTUAL = RAW / "prefill_module_holdout.json"
PROFILE = ROOT / "data/profiles/b200/dsa_prefill_module.json"


def freeze():
    suite = verified(CORE_LOCK)
    probes = {tuple(r["shape"]) for r in verified(PRIMITIVES)["rows"]}
    rows = []
    for case in suite["rows"]:
        b, n = case["shape"]
        if (b, n) in probes:
            raise ValueError("module microbenchmark/holdout overlap")
        for mode in ("eager", "full"):
            pred = predict(dict(problem(b, n), boundary="module", graph_mode=mode))
            rows.append(
                dict(shape=[b, n], mode=mode, source=case["source"], prediction=pred)
            )
    doc = dict(shape_suite_id=suite["id"], targets_pct=dict(p50=20, p90=35), rows=rows)
    return dict(doc, id=digest(doc))


def score(lock, actual, *, replay=False):
    frozen, measured = verified(lock), verified(actual)
    if measured["forecast_id"] != frozen["id"]:
        raise ValueError("forecast/measurement mismatch")
    profile = read_profile("dsa_prefill_module.json") if replay else None
    rows = []
    for f, a in zip(frozen["rows"], measured["rows"], strict=True):
        p = f["prediction"]
        if (f["shape"], f["mode"], p["route"]) != (a["shape"], a["mode"], a["route"]):
            raise ValueError("native dispatch mismatch")
        obs = median(a["samples_us"])
        total = p["latency_us"]
        if replay:
            core = dsa_prefill_core.predict(problem(*f["shape"]))
            if (profile["id"], core["profile_id"], core["route"]) != (
                p["profile_ids"]["module"],
                p["profile_ids"]["core"],
                p["route"]["main"],
            ):
                raise ValueError("replay route or calibration differs from measurement")
            # All non-core services were frozen before measurement. Recompose
            # with the current core and its mapping time, including FULL overlap.
            stages = dict(p["service_us"], core=core["latency_us"])
            total, _ = compose(stages, core, f["mode"], profile)
        err = 100 * (total / obs - 1)
        rows.append(
            dict(
                shape=a["shape"],
                mode=a["mode"],
                route=a["route"]["main"],
                source=f["source"],
                measured_us=obs,
                predicted_us=total,
                ape=abs(err),
                signed_pct=err,
            )
        )
    groups = {}
    for mode in ("eager", "full"):
        group = [r for r in rows if r["mode"] == mode]
        stats = {}
        for name, subset in dict(
            all=group,
            **{
                route: [r for r in group if r["route"] == route]
                for route in sorted({r["route"] for r in group})
            },
        ).items():
            p50, p90 = map(float, np.percentile([r["ape"] for r in subset], [50, 90]))
            stats[name] = dict(
                count=len(subset), p50=p50, p90=p90, passed=p50 <= 20 and p90 <= 35
            )
        groups[mode] = stats
    result = dict(measurement_id=measured["id"], groups=groups, rows=rows)
    if replay:
        return dict(
            result, evaluation="offline_replay", original_forecast_id=frozen["id"]
        )
    return dict(result, forecast_id=frozen["id"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("profile", "freeze", "score", "replay"))
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    persist(
        args.out,
        dict(
            profile=lambda: build(PRIMITIVES),
            freeze=freeze,
            score=lambda: score(LOCK, ACTUAL),
            replay=lambda: score(LOCK, ACTUAL, replay=True),
        )[args.action](),
    )
