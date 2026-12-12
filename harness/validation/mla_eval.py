"""Freeze forecasts, or score an independently collected vLLM core holdout."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import decode as mla
from attention_sim.runtime import predict
from harness.native import persist, sha
from harness.suites.mla_suite import ROOT, SUITE

LOCK = ROOT / "reports/b200/mla/frozen.json"
RAW = ROOT / "data/raw/b200/mla/holdout.json"
SCORE = ROOT / "reports/b200/mla/score.json"


def verified(path):
    """Verify a plain or losslessly packed evidence document by its content ID."""
    path = Path(path)
    if path.suffix == ".json" and not path.exists():
        path = path.with_suffix(".json.gz")
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    if data["id"] != digest({k: v for k, v in data.items() if k != "id"}):
        raise ValueError(f"digest mismatch: {path}")
    return data


def freeze(suite, out, profile=None):
    cfg = verified(suite)
    rows = []
    for shape in cfg["holdout"]:
        pred = predict(mla.shape_spec(*shape), runtime_path=profile)
        rows.append(
            dict(
                shape=shape,
                core_us=pred["core_us"],
                schedule=pred["schedule"],
                dominant=pred["dominant"],
            )
        )
    doc = dict(
        rows=rows,
        suite_id=cfg["id"],
        profile_id=pred["profile_id"],
        solver_sha256=sha(mla.__file__),
        boundary="prepared_absorbed_mla_decode_core",
    )
    if rows[0]["schedule"].get("status") == "source_derived":
        from attention_sim.hardware.loader import profile_path
        from attention_sim.microarch import mla_worker
        from attention_sim.schedules import mla as scheduler

        doc["source_sha256"] = dict(
            worker=sha(mla_worker.__file__), scheduler=sha(scheduler.__file__)
        )
        for row in rows:
            baseline = predict(
                mla.shape_spec(*row["shape"]), runtime_path=profile_path("mla.json")
            )
            row["baseline_us"] = baseline["core_us"]
    doc["id"] = digest(doc)
    persist(out, doc)


def score(lock_path, raw_path):
    lock = verified(lock_path)
    raw = verified(raw_path)
    if raw["forecast_id"] != lock["id"] or raw["boundary"] != lock["boundary"]:
        raise ValueError("incompatible holdout evidence")
    if [r["shape"] for r in raw["rows"]] != [r["shape"] for r in lock["rows"]]:
        raise ValueError("holdout shape mismatch")
    errors = []
    for obs, pred in zip(raw["rows"], lock["rows"]):
        if (
            not obs["verified"]
            or len(obs["samples_us"]) != 7
            or not all(np.isfinite(t) and t > 0 for t in obs["samples_us"])
        ):
            raise ValueError("invalid holdout observation")
        actual = median(obs["samples_us"])
        errors.append(
            dict(
                shape=obs["shape"],
                measured_us=actual,
                predicted_us=pred["core_us"],
                ape_pct=100 * abs(pred["core_us"] / actual - 1),
                dispatch=obs["dispatch"],
            )
        )

    def metric(subset):
        return dict(
            n=len(subset),
            **{
                f"p{q}_pct": float(np.percentile([r["ape_pct"] for r in subset], q))
                for q in (50, 90)
            },
        )

    overall = metric(errors)
    return dict(
        forecast_id=lock["id"],
        measurement_id=raw["id"],
        overall=overall,
        meets_target=overall["p50_pct"] <= 15 and overall["p90_pct"] <= 30,
        by_heads={
            str(h): metric([r for r in errors if r["shape"][1] == h])
            for h in sorted({r["shape"][1] for r in errors})
        },
        by_context={
            name: metric([r for r in errors if lo <= r["shape"][2] <= hi])
            for name, lo, hi in [
                ("short", 1, 64),
                ("medium", 65, 4096),
                ("long", 4097, 131072),
            ]
        },
        dispatch=dict(Counter(r["dispatch"] for r in errors)),
        worst=sorted(errors, key=lambda r: -r["ape_pct"])[:5],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze", "score"])
    p.add_argument("--suite", type=Path, default=SUITE / "suite.json")
    p.add_argument(
        "--profile", type=Path, help="MLA primitive profile for a new forecast"
    )
    p.add_argument("--lock", type=Path, default=LOCK)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.suite, a.out or a.lock, a.profile)
    else:
        persist(a.out or SCORE, score(a.lock, a.raw))
