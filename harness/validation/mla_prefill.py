"""Lock CPU predictions before B200 measurement; replay each cohort separately."""

import argparse
import csv
import gzip
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np
from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import prefill as mla_prefill
from attention_sim.runtime import predict
from attention_sim.schedules import mla_prefill as scheduler
from harness.native import persist, sha
from harness.suites.mla_suite import ROOT, SUITE
from harness.validation.mla_eval import verified

REPORT = ROOT / "reports/b200/mla"
RAW = ROOT / "data/raw/b200/mla"


def catalog():
    with gzip.open(SUITE / "context.csv.gz", "rt") as f:
        return {
            tuple(int(row[k]) for k in ("batch", "heads", "prompt_tokens")): row[
                "archive_kernel_source"
            ]
            for row in csv.DictReader(f)
        }


def freeze(out, *, dispatch_check=False, profile=None):
    suite = verified(SUITE / "prefill_suite.json")
    shapes = catalog()
    groups = {
        "holdout": list(map(tuple, suite["holdout"])),
        "split_and_length": [(1, 1, 8192), (1, 1, 10240), (1, 2, 8192), (1, 1, 32768)],
        "single_token": [s for s in shapes if s[2] == 1],
    }
    if sum(map(len, groups.values())) != len(set().union(*groups.values())):
        raise ValueError("cohort overlap")
    if dispatch_check:
        confirm = [(2, 32, 32), (2, 1, 1024), (1, 1, 12288)]
        if set(confirm) & set().union(*groups.values()):
            raise ValueError("dispatch confirmation overlaps latency evidence")
        groups = {"dispatch_confirmation": confirm}
    rows = []
    for group, subset in groups.items():
        for s in subset:
            pred = predict(
                mla_prefill.shape_spec(*s), runtime_path=profile if s[2] > 1 else None
            )
            rows.append(
                dict(
                    shape=list(s),
                    cohort=group,
                    archive_backend=shapes[s],
                    profile_id=pred["profile_id"],
                    core_us=pred["core_us"],
                    schedule=pred["schedule"],
                )
            )
    routes = {}
    for s in shapes:
        route = predict(mla_prefill.shape_spec(*s))["route"]
        routes[route] = routes.get(route, 0) + 1
    doc = dict(
        suite_id=suite["id"],
        catalog_routes=routes,
        solver_sha256=sha(mla_prefill.__file__),
        schedule_sha256=sha(scheduler.__file__),
        boundary="prepared_mla_core",
        rows=rows,
    )
    doc["id"] = digest(doc)
    persist(out, doc)


def metric(rows):
    vals = [r["ape_pct"] for r in rows]
    p50, p90 = map(float, np.percentile(vals, [50, 90]))
    return dict(
        n=len(rows), p50_pct=p50, p90_pct=p90, meets_target=p50 <= 15 and p90 <= 30
    )


def score(lock_path, raw_path):
    locked, measured = verified(lock_path), verified(raw_path)
    if measured["boundary"] != locked["boundary"]:
        raise ValueError("measurement boundary does not match forecast")
    if measured["forecast_id"] != locked["id"] or len(measured["rows"]) != len(
        locked["rows"]
    ):
        raise ValueError("measurement does not match forecast")
    rows = []
    for p, r in zip(locked["rows"], measured["rows"]):
        times = r["samples_us"]
        if (
            r["shape"] != p["shape"]
            or not r["verified"]
            or len(times) != 7
            or not all(isfinite(t) and t > 0 for t in times)
        ):
            raise ValueError("invalid measurement")
        kernels = r["launches"]
        decode = p["shape"][2] == 1
        family = "fmhasm100" if decode else "flashattentionforwardsm100"
        matches = (
            bool(kernels)
            and family in kernels[0]["name"].lower()
            and kernels[0]["grid"] == p["schedule"]["grid"]
        )
        if "prepare_grid" in p["schedule"]:
            from harness.validation.mla_prefill_diagnostics import match

            matches = match(p["schedule"], kernels)
        elif not decode:
            merge = p["schedule"]["splits"] > 1
            matches = matches and len(kernels) == 1 + int(merge)
            if merge:
                matches = matches and "combine" in kernels[1]["name"].lower()
        actual = median(times)
        rows.append(
            dict(
                shape=p["shape"],
                cohort=p["cohort"],
                predicted_us=p["core_us"],
                measured_us=actual,
                ape_pct=100 * abs(p["core_us"] / actual - 1),
                trace_match=matches,
            )
        )
    cohorts = {}
    for group in dict.fromkeys(r["cohort"] for r in rows):
        subset = [r for r in rows if r["cohort"] == group]
        cohorts[group] = dict(
            **metric(subset),
            trace_matches=sum(r["trace_match"] for r in subset),
            worst=sorted(subset, key=lambda r: -r["ape_pct"])[:5],
        )
    primary = [r for r in rows if r["cohort"] == "holdout"]
    if not primary:
        return dict(
            forecast_id=locked["id"], measurement_id=measured["id"], cohorts=cohorts
        )
    return dict(
        forecast_id=locked["id"],
        measurement_id=measured["id"],
        cohorts=cohorts,
        by_heads={
            str(h): metric([r for r in primary if r["shape"][1] == h])
            for h in sorted({r["shape"][1] for r in primary})
        },
        by_prompt={
            name: metric([r for r in primary if lo <= r["shape"][2] <= hi])
            for name, lo, hi in [
                ("short", 2, 128),
                ("medium", 129, 2048),
                ("long", 2049, 32768),
            ]
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze", "score"])
    p.add_argument(
        "--dispatch-check",
        action="store_true",
        help="freeze three new dispatch confirmation cases",
    )
    p.add_argument("--profile", type=Path, help="expanded MLA profile to freeze")
    p.add_argument("--lock", type=Path, default=REPORT / "prefill_frozen.json")
    p.add_argument("--raw", type=Path, default=RAW / "prefill_holdout.json")
    p.add_argument("--out", type=Path, default=REPORT / "prefill_score.json")
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.lock, dispatch_check=a.dispatch_check, profile=a.profile)
    else:
        persist(a.out, score(a.lock, a.raw))
