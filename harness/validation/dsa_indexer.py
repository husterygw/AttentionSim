"""Lock DSA predictions from prepared-input microbenchmarks and score local holdouts."""

import argparse
import csv
import gzip
from pathlib import Path
from statistics import median

import numpy as np
from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa.indexer import predict
from harness.calibration.dsa_indexer import build
from harness.native import persist
from harness.suites.mla_suite import ROOT
from harness.validation.mla_eval import verified

RAW = ROOT / "data/raw/b200/dsa"
REPORT = ROOT / "reports/b200/dsa"
PROFILE = ROOT / "data/profiles/b200/dsa_indexer.json"


def spec(b, n):
    return dict(
        family="dsa",
        boundary="indexer",
        requests=[dict(id=str(i), past_tokens=n - 1, query_tokens=1) for i in range(b)],
    )


def freeze():
    with gzip.open(ROOT / "configs/suites/ops_simu.csv.gz", "rt") as f:
        catalog = {}
        for r in csv.DictReader(f):
            if (
                r["phase"] == "generation"
                and r["B200"] == "1"
                and r["query"] == "1"
                and r["window"] == "0"
            ):
                catalog.setdefault((int(r["batch"]), int(r["past"]) + 1), r["id"])
    shapes = [
        (b, n)
        for b in (1, 4, 16, 64, 128)
        for n in (64, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
    ]
    supplemental = [
        (3, 2046),
        (6, 2050),
        (12, 3072),
        (24, 10240),
        (40, 24576),
        (63, 8192),
        (65, 8192),
        (80, 49152),
        (112, 2048),
    ]
    trained = {
        (r["batch"], r["length"]) for r in verified(RAW / "primitives.json")["rows"]
    }
    rows = []
    for b, n in shapes + supplemental:
        if (b, n) in trained:
            raise ValueError("shared calibration and validation geometry")
        rows.append(
            dict(
                shape=[b, n],
                source=catalog[b, n] if (b, n) in shapes else "supplemental",
                prediction=predict(spec(b, n)),
            )
        )
    doc = dict(
        rows=rows,
        protocol="B200, warm standard CUDA Graph, prepared V3.2 index operands, model capacity 65536",
    )
    return dict(doc, id=digest(doc))


def score(lock, actual):
    lock, actual = verified(lock), verified(actual)
    if lock["id"] != actual["forecast_id"]:
        raise ValueError("mismatching DSA prediction lock")
    rows = []
    for p, a in zip(lock["rows"], actual["rows"], strict=True):
        pred = p["prediction"]
        if p["shape"] != a["shape"] or pred["route"]["topk"] != a["route"]:
            raise ValueError("DSA holdout shape or route mismatch")
        if not any("sm100_paged_mqa_logits" in k for k in a["graph"]["scan_kernels"]):
            raise ValueError("unexpected AB16 kernel")
        selection = a["graph"]["topk_kernels"]
        if not selection or not any("topk" in k.lower() for k in selection):
            raise ValueError("missing native AB17 selection")
        times = {s: median(t) for s, t in a["samples_us"].items()}
        forecast = dict(indexer=pred["latency_us"], **pred["service_us"])
        rows.append(
            dict(
                shape=p["shape"],
                route=a["route"],
                source=p["source"],
                predicted_us=forecast,
                measured_us=times,
                graph_us=a["graph"]["median_us"],
                ape={s: 100 * abs(forecast[s] / v - 1) for s, v in times.items()},
            )
        )
    groups = {}
    for key, subset in dict(
        all=rows,
        archive=[r for r in rows if r["source"] != "supplemental"],
        supplemental=[r for r in rows if r["source"] == "supplemental"],
        short=[r for r in rows if r["shape"][1] <= 2048],
        long=[r for r in rows if r["shape"][1] > 2048],
        cooperative=[r for r in rows if r["route"] == "cooperative"],
        persistent=[r for r in rows if r["route"] == "persistent"],
    ).items():
        groups[key] = {}
        for s in ("scan", "topk", "indexer"):
            errors = [r["ape"][s] for r in subset]
            absolute = [abs(r["predicted_us"][s] - r["measured_us"][s]) for r in subset]
            groups[key][s] = dict(
                count=len(errors),
                p50=float(np.percentile(errors, 50)),
                p90=float(np.percentile(errors, 90)),
                median_abs_us=median(absolute),
            )
    by_shape = {tuple(r["shape"]): r for r in rows}
    deltas = []
    for b in (1, 4, 16, 64, 128):
        short, long = (by_shape[b, n] for n in (8192, 65536))
        deltas.append(
            dict(
                batch=b,
                from_candidates=8192,
                to_candidates=65536,
                measured_delta_us=long["measured_us"]["indexer"]
                - short["measured_us"]["indexer"],
                predicted_delta_us=long["predicted_us"]["indexer"]
                - short["predicted_us"]["indexer"],
                timeline_delta_us={
                    s: long["graph_us"][s] - short["graph_us"][s]
                    for s in ("scan", "topk", "indexer")
                },
            )
        )
    return dict(
        forecast_id=lock["id"],
        raw_id=actual["id"],
        groups=groups,
        context_growth=deltas,
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("profile", "freeze", "score"))
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.action == "profile":
        result = build(RAW / "primitives.json")
    elif a.action == "freeze":
        result = freeze()
    else:
        result = score(REPORT / "frozen.json", RAW / "holdout.json")
    persist(a.out, result)
