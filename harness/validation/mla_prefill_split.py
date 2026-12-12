"""Freeze split-worker forecasts and compare both models with the same device samples."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, profile_path
from attention_sim.microarch import mla_prefill_split
from attention_sim.paths.mla import prefill as mla_prefill
from attention_sim.runtime import predict
from harness.native import persist, sha
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill import REPORT, RAW, SUITE, metric
from harness.validation.mla_prefill_diagnostics import match

LOCK = REPORT / "prefill_split_frozen.json"
OBS = RAW / "prefill_split_holdout.json"
SCORE = REPORT / "prefill_split_score.json"
STAGES = {
    "scheduler_prepare": "prepare",
    "split_forward": "forward",
    "split_merge": "combine",
}


def forecast(profile=None):
    suite = verified(SUITE / "prefill_split.json")
    rows = []
    for group in ("archive", "synthetic"):
        for s in suite[group]:
            spec = mla_prefill.shape_spec(*s)
            old = predict(spec, runtime_path=profile_path("mla_prefill.json"))
            new = predict(spec, runtime_path=profile)
            rows.append(
                dict(
                    shape=s,
                    group=group,
                    baseline_us=old["core_us"],
                    core_us=new["core_us"],
                    service_us=new["service_us"],
                    schedule=new["schedule"],
                )
            )
    doc = dict(
        suite_id=suite["id"],
        profile_id=new["profile_id"],
        baseline_profile_id=old["profile_id"],
        solver_sha256=sha(mla_prefill_split.__file__),
        boundary="prepared_mla_core",
        rows=rows,
    )
    doc["id"] = digest(doc)
    return doc


def regressions():
    original = verified(REPORT / "prefill_frozen.json")
    suite = verified(SUITE / "prefill_split.json")
    if original["id"] != suite["baseline_lock"]:
        raise ValueError("regression lock changed")
    counts = {"holdout": 0, "single_token": 0}
    for r in original["rows"]:
        if r["cohort"] in counts:
            # Replay the non-split reference that accompanied this split-worker release.
            ref = profile_path("mla_prefill.json") if r["shape"][2] > 1 else None
            result = predict(mla_prefill.shape_spec(*r["shape"]), runtime_path=ref)
            if (result["core_us"], result["profile_id"]) != (
                r["core_us"],
                r["profile_id"],
            ):
                raise ValueError("non-split regression")
            counts[r["cohort"]] += 1
    return counts


def replay_seen(profile=None):
    cases = []
    for label in ("holdout", "dispatch"):
        name = "prefill_" + label
        obs = verified(RAW / f"{name}.json")
        original = verified(
            REPORT
            / (
                "prefill_frozen.json"
                if label == "holdout"
                else "prefill_dispatch_frozen.json"
            )
        )
        if obs["forecast_id"] != original["id"]:
            raise ValueError("historical forecast mismatch")
        for r, p in zip(obs["rows"], original["rows"]):
            if r["shape"] != p["shape"]:
                raise ValueError("historical shape mismatch")
            if r["shape"][2] == 1 or p["schedule"]["splits"] == 1:
                continue
            new = predict(mla_prefill.shape_spec(*r["shape"]), runtime_path=profile)
            cases.append(
                dict(
                    shape=r["shape"],
                    measured_us=median(r["samples_us"]),
                    baseline_us=p["core_us"],
                    core_us=new["core_us"],
                )
            )
    return cases


def score(lock_path=LOCK, raw_path=OBS, profile=None):
    lock, raw = verified(lock_path), verified(raw_path)
    if (
        lock != forecast(profile)
        or raw["forecast_id"] != lock["id"]
        or raw["boundary"] != lock["boundary"]
    ):
        raise ValueError("forecast mismatch")
    if len(raw["rows"]) != len(lock["rows"]):
        raise ValueError("incomplete measurements")
    rows = []
    for p, r in zip(lock["rows"], raw["rows"]):
        times = r["samples_us"]
        if (
            p["shape"] != r["shape"]
            or not r["verified"]
            or len(times) != 7
            or not all(isfinite(t) and t > 0 for t in times)
        ):
            raise ValueError("invalid observation")
        target = median(times)
        sched = p["schedule"]
        stages = r["stages"]
        if set(stages) != set(STAGES.values()) or any(
            len(stage["samples_us"]) != 7
            or not all(isfinite(t) and t > 0 for t in stage["samples_us"])
            for stage in stages.values()
        ):
            raise ValueError("invalid stage measurement")
        observed = {k: median(stages[v]["samples_us"]) for k, v in STAGES.items()}
        rows.append(
            dict(
                shape=p["shape"],
                group=p["group"],
                reserved=r["reserved"],
                active=r["active"],
                route_match=match(sched, list(stages.values()))
                and sched["reserved_splits"] == r["reserved"]
                and [sched["active_splits"]] * p["shape"][0] == r["active"],
                measured_us=target,
                baseline_us=p["baseline_us"],
                core_us=p["core_us"],
                baseline_ape_pct=abs(p["baseline_us"] / target - 1) * 100,
                ape_pct=abs(p["core_us"] / target - 1) * 100,
                stage_measured_us=observed,
                stage_predicted_us=p["service_us"],
            )
        )
    synth = [r for r in rows if r["group"] == "synthetic"]
    archived = [r for r in rows if r["group"] == "archive"]
    synth_score = metric(synth)
    return dict(
        forecast_id=lock["id"],
        measurement_id=raw["id"],
        archive_each_le30=all(r["ape_pct"] <= 30 for r in archived),
        synthetic=synth_score,
        synthetic_baseline=metric([{"ape_pct": r["baseline_ape_pct"]} for r in synth]),
        by_reserved={
            str(s): metric([r for r in synth if r["reserved"] == s]) for s in (2, 3, 4)
        },
        route_matches=sum(r["route_match"] for r in rows),
        regressions=regressions(),
        historical_diagnostics=replay_seen(profile),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--raw", type=Path, default=OBS)
    parser.add_argument("--out", type=Path, default=SCORE)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        persist(args.lock, forecast(args.profile))
    else:
        persist(args.out, score(args.lock, args.raw, args.profile))
