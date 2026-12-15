"""Lock AB18 cases, compare local latencies and score paired interventions."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median
import numpy as np
from attention_sim.hardware.loader import digest
from attention_sim.runtime import predict
from harness.calibration.dsa_decode import build
from harness.native import persist
from harness.suites.dsa_sparse_core import access, problem
from harness.suites.mla_suite import ROOT
from harness.validation.mla_eval import verified

RAW = ROOT / "data/raw/b200/dsa"
REPORT = ROOT / "reports/b200/dsa"
EXAMPLE = ROOT / "configs/cases/dsa_sparse_core.json"
VARIANTS = dict(
    recent=("recent", "sorted", "permuted"),
    cluster=("cluster", "sorted", "permuted"),
    random=("random", "sorted", "permuted"),
    shuffled=("random", "shuffled", "permuted"),
    remapped=("random", "sorted", "linear"),
)
PAIRS = (
    ("recent", "cluster", "distribution"),
    ("cluster", "random", "distribution"),
    ("recent", "random", "distribution"),
    ("random", "shuffled", "order"),
    ("random", "remapped", "page_map"),
)


def operands(row):
    if row["variant"] == "indexer":
        spec = json.loads(EXAMPLE.read_text())
        table = [r["page_table"] for r in spec["requests"]]
        ids = [r["selected_ids"] for r in spec["requests"]]
        return table, ids
    b, h, n = row["shape"]
    return access(b, n, min(n, 2048), *VARIANTS[row["variant"]], row["seed"])


def freeze(capacity=False):
    with gzip.open(ROOT / "configs/suites/ops_simu.csv.gz", "rt") as f:
        catalog = {}
        for r in csv.DictReader(f):
            if r["B200"] == "1" and r["phase"] == "generation" and r["query"] == "1" and r["window"] == "0":
                catalog.setdefault((int(r["batch"]), int(r["past"]) + 1), r["id"])
    # Entire (B,H,N,K) groups disjoint from primitive training; vary ordering within each.
    shapes = [
        (1, 8, 512),
        (2, 16, 512),
        (4, 32, 512),
        (8, 64, 512),
        (2, 128, 512),
        (3, 16, 2048),
        (6, 64, 2048),
        (1, 8, 16384),
        (2, 16, 16384),
        (4, 32, 16384),
        (8, 64, 16384),
        (16, 128, 16384),
        (32, 16, 16384),
        (12, 32, 8192),
        (24, 64, 32768),
        (4, 8, 12288),
        (8, 128, 24576),
    ]
    extra = [(1, 16, 16384), (1, 64, 16384)]
    prefix = "sparse_capacity" if capacity else "sparse"
    if capacity:
        shapes = [
            (48, 64, 16384),
            (64, 16, 16384),
            (80, 8, 12288),
            (96, 64, 16384),
            (112, 32, 24576),
            (128, 128, 16384),
            (128, 16, 16384),
        ]
        extra = []
    trained = {
        (r["b"], r["h"], r["n"], r["k"]) for r in verified(RAW / f"{prefix}_primitives.json")["rows"]
    }
    rows = []
    for b, h, n in shapes + extra:
        if (b, h, n, min(n, 2048)) in trained:
            raise ValueError("overlapping validation geometry")
        variants = (
            ["indexer"]
            if (b, h, n) not in shapes
            else (["recent", "shuffled", "remapped"] if n <= 2048 else list(VARIANTS))
        )
        for v in variants:
            row = dict(
                shape=[b, h, n],
                variant=v,
                seed=73911 + b + n,
                source=catalog.get((b, n), "supplemental"),
            )
            table, ids = operands(row)
            spec = problem(h, n, table, ids)
            row.update(input_id=digest(spec), prediction=predict(spec))
            rows.append(row)
    doc = dict(
        rows=rows,
        paired_noise_rule="median paired delta must exceed max(0.3 us, 5% of faster run, 3 x paired MAD)",
        example_id=digest(json.loads(EXAMPLE.read_text())),
    )
    return dict(doc, id=digest(doc))


def score(lock, actual):
    lock, actual = verified(lock), verified(actual)
    if actual["forecast_id"] != lock.get("forecast_id",lock["id"]):
        raise ValueError("invalid forecast lock")
    rows = []
    by_shape = {}
    for r, a in zip(lock["rows"], actual["rows"], strict=True):
        _, h, n = r["shape"]
        request = problem(h, n, *operands(r))
        if digest(request) != r["input_id"]:
            raise ValueError("sparse operand mismatch")
        p = predict(request)
        if r["input_id"] != a["input_id"] or p["backend"] != a["backend"]:
            raise ValueError("input or native route mismatch")
        forecast = dict(core=p["latency_us"], gather=p["independent_gather_us"])
        obs = {s: median(v) for s, v in a["samples_us"].items()}
        errors = {s: abs(v / obs[s] - 1) * 100 for s, v in forecast.items()}
        row = dict(
            shape=r["shape"],
            variant=r["variant"],
            backend=p["backend"],
            source=r["source"],
            predicted_us=forecast,
            measured_us=obs,
            ape=errors,
            geometry=p["geometry"],
        )
        rows.append(row)
        by_shape.setdefault(tuple(r["shape"]), {})[r["variant"]] = (row, a)
    interventions = []
    for shape, group in by_shape.items():
        # With N<=K every legal selection is the whole prefix. Only its order
        # and its physical page map can be intervened on independently.
        pairs = (
            PAIRS
            if shape[2] > 2048
            else [("recent", "shuffled", "order"), ("recent", "remapped", "page_map")]
        )
        for a, b, kind in pairs:
            if a not in group or b not in group:
                continue
            x, x_raw = group[a]
            y, y_raw = group[b]
            delta = np.asarray(y_raw["round_us"]) - x_raw["round_us"]
            measured = float(np.median(delta))
            threshold = max(
                0.3,
                0.05 * min(x["measured_us"]["core"], y["measured_us"]["core"]),
                3 * float(np.median(abs(delta - measured))),
            )
            pred = y["predicted_us"]["core"] - x["predicted_us"]["core"]
            interventions.append(
                dict(
                    shape=list(shape),
                    change=[a, b],
                    kind=kind,
                    backend=x["backend"],
                    delta_us=measured,
                    forecast_delta_us=pred,
                    threshold_us=threshold,
                    correct=bool(pred * measured > 0) if abs(measured) > threshold else None,
                )
            )
    groups = {}
    for key, sub in {
        "all": rows,
        **{
            backend: [r for r in rows if r["backend"] == backend]
            for backend in sorted({r["backend"] for r in rows})
        },
    }.items():
        groups[key] = {}
        for s in ("core", "gather"):
            err = [r["ape"][s] for r in sub]
            groups[key][s] = dict(
                count=len(err),
                p50=float(np.percentile(err, 50)),
                p90=float(np.percentile(err, 90)),
            )
    direction = {}
    for tag in ("all", "distribution", "order", "page_map"):
        tests = [v["correct"] for v in interventions if tag == "all" or v["kind"] == tag]
        direction[tag] = dict(
            correct=sum(x is True for x in tests),
            significant=sum(x is not None for x in tests),
            tested=len(tests),
        )
    return dict(
        forecast_id=lock.get("forecast_id",lock["id"]),
        raw_id=actual["id"],
        groups=groups,
        direction=direction,
        rows=rows,
        interventions=interventions,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("profile", "freeze", "score"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--capacity", action="store_true")
    a = ap.parse_args()
    prefix = "sparse_capacity" if a.capacity else "sparse"
    if a.action == "profile":
        result = build()
    elif a.action == "freeze":
        result = freeze(a.capacity)
    else:
        result = score(RAW / f"{prefix}_inputs.json", RAW / f"{prefix}_holdout.json")
    persist(a.out, result)
