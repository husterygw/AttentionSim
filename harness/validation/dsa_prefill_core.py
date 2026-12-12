"""Freeze CPU forecasts before timing native DSA first-prompt core kernels."""

import argparse
import csv
import gzip
from pathlib import Path
from statistics import median
import numpy as np
from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa.prefill_core import estimate
from attention_sim.paths.dsa.prefill_core import predict
from harness.calibration.dsa_prefill_core import build
from harness.native import persist
from harness.validation.dsa_prefill_indexer import RAW, REPORT, ROOT
from harness.validation.mla_eval import verified

PRIMITIVES = RAW / "prefill_core_primitives.json"
LOCK = REPORT / "prefill_core_frozen.json"
ACTUAL = RAW / "prefill_core_holdout.json"


def problem(b, n):
    return dict(
        family="dsa",
        boundary="core",
        q_heads=128,
        requests=[dict(id=str(i), query_tokens=n, past_tokens=0) for i in range(b)],
    )


def freeze():
    shapes = {}
    with gzip.open(ROOT / "configs/suites/ops_simu.csv.gz", "rt") as src:
        for r in csv.DictReader(src):
            if (r["B200"], r["phase"], r["past"], r["window"]) == (
                "1",
                "context",
                "0",
                "0",
            ):
                b, n = int(r["batch"]), int(r["query"])
                if b <= 128 and 1 < n and b * n <= 8192:
                    shapes.setdefault((b, n), r["id"])
    assert len(shapes) >= 36
    for n in (1023, 1025, 2047, 2049, 4095, 4097):
        shapes.setdefault((1, n), "threshold")
    for shape in ((3, 2432), (5, 1400), (96, 48)):
        shapes.setdefault(shape, "supplemental")
    trained = {(r["batch"], r["length"]) for r in verified(PRIMITIVES)["rows"]}
    if trained & shapes.keys():
        raise ValueError(("probe/holdout overlap", trained & shapes.keys()))
    rows = [
        dict(
            shape=[b, n],
            source=src,
            seed=72973 + b * 31 + n,
            prediction=predict(problem(b, n)),
        )
        for (b, n), src in sorted(shapes.items())
    ]
    doc = dict(rows=rows, targets_pct={"p50": 15, "p90": 30})
    return dict(doc, id=digest(doc))


def score(lock, actual, *, replay=False):
    lock, actual = verified(lock), verified(actual)
    if actual["forecast_id"] != lock["id"]:
        raise ValueError("forecast/measurement mismatch")
    rows = []
    for f, a in zip(lock["rows"], actual["rows"], strict=True):
        b, n = f["shape"]
        p = f["prediction"]
        route = p["route"]
        if f["shape"] != a["shape"] or route != a["route"]:
            raise ValueError("native shape/route mismatch")
        if replay:
            current = predict(problem(b, n))
            if (current["route"], current["profile_id"]) != (route, p["profile_id"]):
                raise ValueError("replay route or calibration differs from measurement")
            p = current
        obs = median(a["samples_us"])
        estimates = {"shape": p["latency_us"]}
        if route == "sparse_mqa":
            real = estimate(b, n, a["near_slot_fraction"])
            if (
                real["profile_id"] != p["profile_id"]
                or real["latency_us"] != a["explicit_us"]
            ):
                raise ValueError("trace replay mismatch")
            estimates["trace"] = real["latency_us"]
        rows.append(
            dict(
                shape=[b, n],
                source=f["source"],
                route=route,
                measured_us=obs,
                predicted_us=estimates,
                ape={k: 100 * abs(v / obs - 1) for k, v in estimates.items()},
            )
        )
    stats = {}
    for group, sub in dict(
        all=rows,
        sparse_long=[
            r for r in rows if r["route"] == "sparse_mqa" and r["shape"][1] > 2048
        ],
        archive=[r for r in rows if r["source"].startswith("context-")],
        **{
            route: [r for r in rows if r["route"] == route]
            for route in ("sparse_mqa", "dense_mha", "masked_mha")
        },
    ).items():
        stats[group] = {}
        for kind in ("shape", "trace"):
            targets = [r["ape"][kind] for r in sub if kind in r["ape"]]
            if targets:
                p50, p90 = map(float, np.percentile(targets, [50, 90]))
                stats[group][kind] = dict(
                    count=len(targets), p50=p50, p90=p90, passed=p50 <= 15 and p90 <= 30
                )
    result = dict(measurement_id=actual["id"], stats=stats, rows=rows)
    if replay:
        return dict(
            result, evaluation="offline_replay", original_forecast_id=lock["id"]
        )
    return dict(result, forecast_id=lock["id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["profile", "freeze", "score", "replay"])
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(
        a.out,
        {
            "profile": lambda: build(PRIMITIVES),
            "freeze": freeze,
            "score": lambda: score(LOCK, ACTUAL),
            "replay": lambda: score(LOCK, ACTUAL, replay=True),
        }[a.action](),
    )
