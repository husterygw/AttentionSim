"""Lock DSA first-prefill shapes and score executed and skipped paths separately."""

import argparse
import csv
import gzip
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.runtime import predict
from harness.calibration.dsa_prefill_indexer import build
from harness.native import persist
from harness.suites.mla_suite import ROOT
from harness.validation.mla_eval import verified

RAW = ROOT / "data/raw/b200/dsa"
REPORT = ROOT / "reports/b200/dsa"


def problem(b, n, mode="eager", budget=512):
    return {
        "family": "dsa",
        "boundary": "indexer",
        "graph_mode": mode,
        "logits_workspace_mib": budget,
        "requests": [
            {"id": str(i), "past_tokens": 0, "query_tokens": n} for i in range(b)
        ],
    }


def freeze():
    catalog = {}
    with gzip.open(ROOT / "configs/suites/ops_simu.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if (r["B200"], r["phase"], r["past"], r["window"]) == (
                "1",
                "context",
                "0",
                "0",
            ):
                b, n = int(r["batch"]), int(r["query"])
                if b <= 128 and 1 < n and b * n <= 8192:
                    catalog.setdefault((b, n), r["id"])
    trained = {
        (r["batch"], r["length"])
        for r in verified(RAW / "prefill_index_primitives.json")["rows"]
    }
    shapes = sorted(catalog.keys() - trained)
    assert len(shapes) >= 36
    cases = [(b, n, 512) for b, n in shapes] + [
        (1, n, 512) for n in (1023, 1025, 2047, 2049, 4095, 4097)
    ]
    cases += [(4, 1024, 4), (3, 2049, 32)]
    # New shapes unseen during the first composition experiment, including non-power-of-two batches.
    fresh = [
        (b, n, 512)
        for b in (1, 2, 4, 8, 16, 32, 64, 128)
        for n in (56, 184, 352, 736, 1216, 1680, 2432, 3456, 4608, 7040)
        if b * n <= 8192
    ]
    fresh += [
        (3, 1536, 512),
        (5, 1024, 512),
        (6, 1280, 512),
        (12, 512, 512),
        (24, 192, 512),
        (48, 96, 512),
        (96, 48, 512),
    ]
    cases += fresh
    rows = []
    for b, n, budget in cases:
        assert (b, n) not in trained
        for mode in ("eager", "full"):
            rows.append(
                {
                    "shape": [b, n],
                    "mode": mode,
                    "budget": budget,
                    "source": catalog.get((b, n), "supplemental"),
                    "fresh": (b, n, budget) in fresh,
                    "seed": 72973 + b * 31 + n,
                    "prediction": predict(problem(b, n, mode, budget)),
                }
            )
    doc = {"rows": rows, "targets": {"p50": 10, "p90": 20}}
    return dict(doc, id=digest(doc))


def score(lock, actual):
    lock, actual = verified(lock), verified(actual)
    if actual["forecast_id"] != lock["id"]:
        raise ValueError("forecast/measurement mismatch")
    rows = []
    for r, a in zip(lock["rows"], actual["rows"], strict=True):
        for key in ("shape", "mode", "budget"):
            if r[key] != a[key]:
                raise ValueError("shape/mode mismatch")
        p = r["prediction"]
        match = (
            p["route"] == a["route"]
            and p["geometry"]["chunk_requests"] == a["executed_chunks"]
        )
        measured = median(a["samples_us"]) if a["samples_us"] else 0.0
        obs = {s: median(t) for s, t in a["stages_us"].items()}
        obs["total"] = measured
        forecasts = dict(p["service_us"], total=p["latency_us"])
        errors = {s: 100 * abs(forecasts[s] / v - 1) for s, v in obs.items() if v > 0}
        rows.append(
            {
                "fresh": r["fresh"],
                "shape": r["shape"],
                "mode": r["mode"],
                "budget": r["budget"],
                "route": a["route"],
                "match": match,
                "predicted_us": forecasts,
                "observed_us": obs,
                "ape": errors,
                "abs_us": abs(p["latency_us"] - measured),
            }
        )
    stats = {}
    for tag, sub in {
        "all": rows,
        "fresh": [r for r in rows if r["fresh"]],
        "archive": [
            r for r, a in zip(rows, lock["rows"]) if a["source"] != "supplemental"
        ],
        "eager": [r for r in rows if r["mode"] == "eager"],
        "full": [r for r in rows if r["mode"] == "full"],
        "short": [r for r in rows if r["shape"][1] <= 2048],
        "long": [r for r in rows if r["shape"][1] > 2048],
    }.items():
        active = [r for r in sub if "total" in r["ape"]]

        def quant(vals):
            return {
                "p50": float(np.percentile(vals, 50)),
                "p90": float(np.percentile(vals, 90)),
            }

        stats[tag] = {
            "cases": len(sub),
            "executed": len(active),
            "skip": len(sub) - len(active),
            "matched": sum(r["match"] for r in sub),
            "ape": {
                s: quant([r["ape"][s] for r in active])
                for s in ("total", "gather", "scan", "topk")
            },
            "absolute_us": quant([r["abs_us"] for r in active]),
        }
    return {
        "forecast_id": lock["id"],
        "raw_id": actual["id"],
        "stats": stats,
        "rows": rows,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("profile", "freeze", "score"))
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.action == "profile":
        result = build(RAW / "prefill_index_primitives.json")
    elif a.action == "freeze":
        result = freeze()
    else:
        result = score(
            REPORT / "prefill_index_frozen.json", RAW / "prefill_index_holdout.json"
        )
    persist(a.out, result)
