"""Freeze shape-only forecasts, then replay the paired observed-selection comparison."""

import argparse
import base64
import csv
import gzip
from pathlib import Path
from statistics import median
import zlib

import numpy as np
from attention_sim.hardware.loader import digest
from harness.calibration.dsa_module import build
from attention_sim.paths.dsa import sparse_core as dsa_sparse_core
from attention_sim.runtime import predict
from harness.native import persist
from harness.suites.mla_suite import ROOT
from harness.validation.mla_eval import verified

RAW = ROOT / "data/raw/b200/dsa"
REPORT = ROOT / "reports/b200/dsa"


def problem(b, n):
    return dict(
        family="dsa",
        boundary="module",
        requests=[dict(id=str(i), query_tokens=1, past_tokens=n - 1) for i in range(b)],
    )


def freeze():
    with gzip.open(ROOT / "configs/suites/ops_simu.csv.gz", "rt") as f:
        catalog = {}
        for r in csv.DictReader(f):
            if (r["B200"], r["phase"], r["query"], r["window"]) == (
                "1",
                "generation",
                "1",
                "0",
            ):
                catalog.setdefault((int(r["batch"]), int(r["past"]) + 1), r["id"])
    rows = []
    # Fresh full-layer geometries after the pilot identified concurrent Q concat and ID remap.
    shapes = [
        (b, n)
        for b in (1, 2, 4, 8, 16, 32)
        for n in (64, 256, 1024, 4096, 16384, 65536)
    ]
    shapes += [
        (3, 2048),
        (6, 2048),
        (48, 2048),
        (48, 16384),
        (80, 4096),
        (96, 16384),
        (112, 8192),
        (128, 24576),
    ]
    for b, n in shapes:
        rows.append(
            dict(
                shape=[b, n],
                source=catalog.get((b, n), "supplemental"),
                seed=81781 + 17 * b + n,
                prediction=predict(problem(b, n)),
            )
        )
    doc = dict(
        rows=rows,
        targets=dict(p50=20, p90=35),
        gpu="B200",
        selection="synthetic_uniform",
    )
    return dict(doc, id=digest(doc))


def encode_values(matrix):
    raw = np.asarray(matrix, dtype="<i4").tobytes()
    return base64.b64encode(zlib.compress(raw)).decode("ascii")


def score(lock, actual):
    lock, actual = verified(lock), verified(actual)
    if actual["forecast_id"] != lock["id"]:
        raise ValueError("holdout does not belong to forecast")
    rows = []
    for r, a in zip(lock["rows"], actual["rows"], strict=True):
        b, n = r["shape"]
        if r["shape"] != a["shape"]:
            raise ValueError("holdout order mismatch")
        p = r["prediction"]
        spec = problem(b, n)
        for field in ("selected_ids", "page_table"):
            raw = zlib.decompress(base64.b64decode(a[field], validate=True))
            matrix = np.frombuffer(raw, dtype="<i4").reshape(
                b, min(n, 2048) if field == "selected_ids" else (n + 63) // 64
            )
            for req, values in zip(spec["requests"], matrix, strict=True):
                req[field] = values.tolist()
        core = dsa_sparse_core.predict(dict(spec, boundary="sparse_core", q_heads=128))
        if core.get("profile_id") != p["profile_ids"]["core"] or core["geometry"][
            "selected_per_request"
        ] != min(n, 2048):
            raise ValueError("observed selection differs from the frozen core contract")
        # Only the physical selection changes. Preserve every other frozen service.
        trace_us = (
            sum(dict(p["service_us"], sparse_core=core["latency_us"]).values())
            - p["parallel_us"]["concat_q_and_index_mapping"]
        )
        obs = median(a["samples_us"])
        rows.append(
            dict(
                shape=r["shape"],
                source=r["source"],
                observed_us=obs,
                shape_us=p["latency_us"],
                trace_us=trace_us,
                shape_ape=100 * abs(p["latency_us"] / obs - 1),
                trace_ape=100 * abs(trace_us / obs - 1),
                timeline_us=a["stage_us"],
                predicted_stages_us=p["service_us"],
            )
        )
    groups = {}
    for name, subset in dict(
        all=rows,
        short=[r for r in rows if r["shape"][1] <= 2048],
        long=[r for r in rows if r["shape"][1] > 2048],
        archive=[r for r in rows if r["source"] != "supplemental"],
        large_batch=[r for r in rows if r["shape"][0] > 32],
    ).items():
        groups[name] = dict(count=len(subset))
        for method in ("shape", "trace"):
            err = [r[method + "_ape"] for r in subset]
            groups[name][method] = dict(
                p50=float(np.percentile(err, 50)), p90=float(np.percentile(err, 90))
            )
    return dict(forecast_id=lock["id"], raw_id=actual["id"], groups=groups, rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("profile", "freeze", "score"))
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.action == "profile":
        result = build(RAW / "module_primitives.json")
    elif a.action == "freeze":
        result = freeze()
    else:
        result = score(REPORT / "module_frozen.json", RAW / "module_holdout.json")
    persist(a.out, result)
