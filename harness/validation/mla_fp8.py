"""Freeze CPU forecasts before paired local timing, then independently replay the score."""

import argparse
from pathlib import Path
from statistics import median
import numpy as np
from attention_sim.hardware.loader import read_profile, digest
from attention_sim.paths.mla.decode import shape_spec
from attention_sim.paths.mla.fp8 import boundaries, BOUNDARIES
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.mla_workers import metrics, observed, differences
from harness.suites.mla_suite import SUITE


def freeze(suite, out, profile_path=None):
    manifest = verified(suite)
    profile = read_profile("mla_fp8_worker.json", profile_path)
    rows = []
    for shape in manifest["holdout"]:
        spec = shape_spec(*shape)
        fp = predict(dict(spec, kv_dtype="fp8"), runtime_path=profile_path)
        bf = predict(spec)
        rows.append(
            dict(
                shape=shape,
                fp8=fp["boundary_us"],
                bf16=boundaries(bf["core_us"], "bf16", *shape[:2], profile),
                schedule=fp["schedule"],
            )
        )
    doc = dict(
        suite_id=manifest["id"],
        profile_id=profile["id"],
        bf16_profile_id=bf["profile_id"],
        rows=rows,
    )
    persist(out, dict(doc, id=digest(doc)))


def score(lock, raw, out):
    lock, raw = verified(lock), verified(raw)
    if lock["id"] != raw["forecast_id"]:
        raise ValueError("observations belong to another lock")
    rows = []
    for p, r in zip(lock["rows"], raw["rows"], strict=True):
        if p["shape"] != r["shape"]:
            raise ValueError("shape mismatch")
        actual = {
            d: {k: median(v) for k, v in r[d]["samples_us"].items()}
            for d in ("fp8", "bf16")
        }

        def speedup(data):
            return {k: data["bf16"][k] / data["fp8"][k] for k in BOUNDARIES}

        rows.append(
            dict(
                shape=p["shape"],
                observed_us=actual,
                within_reference_tolerance={
                    d: r[d]["within_reference_tolerance"] for d in actual
                },
                forecast_us={d: p[d] for d in actual},
                measured_speedup=speedup(actual),
                predicted_speedup=speedup(p),
                schedule_mismatch=differences(p["schedule"], observed(r["fp8"])),
            )
        )

    def errors(pred, actual):
        return metrics(
            [abs(a / b - 1) * 100 for a, b in zip(pred, actual, strict=True)]
        )

    latency = {
        d: {
            k: errors(
                [r["forecast_us"][d][k] for r in rows],
                [r["observed_us"][d][k] for r in rows],
            )
            for k in rows[0]["forecast_us"][d]
        }
        for d in ("fp8", "bf16")
    }
    gains = {}
    for k in BOUNDARIES:
        a = [r["measured_speedup"][k] for r in rows]
        p = [r["predicted_speedup"][k] for r in rows]
        gains[k] = dict(
            error=errors(p, a),
            measured_quantiles=np.percentile(a, [10, 50, 90]).tolist(),
            predicted_quantiles=np.percentile(p, [10, 50, 90]).tolist(),
            direction_correct=sum(
                (x > 1) == (y > 1) for x, y in zip(p, a, strict=True)
            ),
        )
    by_context = {}
    for name, lo, hi in (
        ("short", 1, 64),
        ("medium", 65, 4096),
        ("long", 4097, float("inf")),
    ):
        strata = [r for r in rows if lo <= r["shape"][2] <= hi]
        if strata:
            by_context[name] = {
                k: dict(
                    latency_error=errors(
                        [r["forecast_us"]["fp8"][k] for r in strata],
                        [r["observed_us"]["fp8"][k] for r in strata],
                    ),
                    median_measured_speedup=median(
                        r["measured_speedup"][k] for r in strata
                    ),
                )
                for k in BOUNDARIES
            }
    within = [r for r in rows if all(r["within_reference_tolerance"].values())]
    numerical = {
        d: dict(
            passed_shapes=sum(r[d]["within_reference_tolerance"] for r in raw["rows"]),
            mismatched_elements=sum(r[d]["mismatched_elements"] for r in raw["rows"]),
            checked_elements=sum(r[d]["checked_elements"] for r in raw["rows"]),
            largest_absolute_error=max(
                r[d]["max_abs_reference_error"] for r in raw["rows"]
            ),
        )
        for d in ("bf16", "fp8")
    }
    core = latency["fp8"]["core"]
    doc = dict(
        forecast_id=lock["id"],
        observation_id=raw["id"],
        latency_error=latency,
        numerical_reference=numerical,
        core_error_on_reference_passing_pairs=errors(
            [r["forecast_us"]["fp8"]["core"] for r in within],
            [r["observed_us"]["fp8"]["core"] for r in within],
        )
        if within
        else None,
        speedup=gains,
        by_context=by_context,
        core_target_met=core["p50_pct"] <= 15 and core["p90_pct"] <= 30,
        matched_schedules=sum(not r["schedule_mismatch"] for r in rows),
        rows=rows,
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--suite", type=Path, default=SUITE / "fp8_decode.json")
    f.add_argument("--profile", type=Path)
    f.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    for key in ("lock", "raw", "out"):
        s.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.suite, a.out, a.profile)
    else:
        score(a.lock, a.raw, a.out)
