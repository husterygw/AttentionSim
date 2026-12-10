"""Double forecast, blind confirmation, diagnostic replay and promotion gate for FA4."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest, profile_path, read_profile
from attention_sim.microarch import mla_nonsplit
from attention_sim.runtime import predict
from attention_sim.paths.mla_prefill import shape_spec
from harness.native import persist, sha
from harness.calibration.mla_nonsplit import group, reserved
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill import metric, RAW, REPORT, SUITE
from harness.validation.mla_prefill_diagnostics import match

LOCK = REPORT / "nonsplit_frozen.json"
OBS = RAW / "nonsplit_holdout.json"
SCORE = REPORT / "nonsplit_score.json"


def forecast(profile=None):
    suite = verified(SUITE / "prefill_nonsplit.json")
    rows = []
    for s in suite["holdout"]:
        spec = shape_spec(*s)
        old = predict(spec, runtime_path=profile_path("mla_prefill.json"))
        candidate = predict(
            spec, runtime_path=profile or profile_path("mla_nonsplit.json")
        )
        if candidate["schedule"]["splits"] != 1:
            raise ValueError("expected a non-split shape")
        rows.append(
            dict(
                shape=s,
                baseline_us=old["core_us"],
                core_us=candidate["core_us"],
                schedule=candidate["schedule"],
            )
        )
    doc = dict(
        suite_id=suite["id"],
        boundary="prepared_mla_core",
        baseline_profile_id=old["profile_id"],
        profile_id=candidate["profile_id"],
        solver_sha256=sha(mla_nonsplit.__file__),
        rows=rows,
    )
    doc["id"] = digest(doc)
    return doc


def summarize(rows):
    def stats(field):
        data = [{"ape_pct": 100 * abs(r[field] / r["measured_us"] - 1)} for r in rows]
        return dict(
            **metric(data), under=sum(r[field] < r["measured_us"] for r in rows)
        )

    return dict(old=stats("baseline_us"), candidate=stats("core_us"))


def regression():
    counts = {}
    for file, label in (
        ("prefill_split_frozen", "split"),
        ("prefill_frozen", "single_token"),
    ):
        lock = verified(REPORT / f"{file}.json")
        n = 0
        for r in lock["rows"]:
            if label == "single_token" and r["shape"][2] != 1:
                continue
            pred = predict(shape_spec(*r["shape"]))
            if pred["core_us"] != r["core_us"] or pred["schedule"] != r["schedule"]:
                raise ValueError(f"{label} regression at {r['shape']}")
            n += 1
        counts[label] = n
    return counts


def primitive_checks(profile):
    data = json.loads((RAW / "nonsplit_primitives.json").read_text())
    cal = read_profile("mla_nonsplit.json", profile)
    if cal["raw_sha256"] != sha(RAW / "nonsplit_primitives.json"):
        return {"scope": "custom profile has different calibration evidence"}
    checks = {}
    pairs = {}
    for r in data["rows"]:
        b, h, q, k = r["shape"]
        t = median(r["samples_us"])
        pairs[tuple(r["shape"]), r["shared"]] = t
        if r["shared"] or not reserved(b, h, q, k):
            continue
        f = (
            mla_nonsplit.static_features if q <= 256 else mla_nonsplit.varlen_features
        )(b, h, q, k, data["sm"])
        estimate = sum(f[key] * v for key, v in cal["coefficients"][group(q)].items())
        checks.setdefault(group(q), []).append({"ape_pct": 100 * abs(estimate / t - 1)})
    sharing = [pairs[s, False] / v for (s, shared), v in pairs.items() if shared]
    entries = []
    for r in data["entries"]:
        variants = r["variants"]
        times = {
            k: median(t for batch in v["events"] for t in batch)
            for k, v in variants.items()
        }
        entries.append(
            dict(
                shape=r["shape"],
                vllm_allocated_us=times["vllm_allocated"],
                direct_allocated_us=times["direct_allocated"],
                direct_reuse_us=times["direct_reuse"],
                identical_grid=len(
                    {tuple(v["trace"]["grid"]) for v in variants.values()}
                )
                == 1,
            )
        )
    return dict(
        rectangles=len(data["rows"]),
        reserved={k: metric(v) for k, v in checks.items()},
        shared_controls=len(sharing),
        median_private_to_shared=median(sharing),
        entry_checks=entries,
    )


def score(lock_path=LOCK, raw_path=OBS, profile=None):
    lock, obs = verified(lock_path), verified(raw_path)
    if (
        lock != forecast(profile)
        or obs["forecast_id"] != lock["id"]
        or lock["boundary"] != obs["boundary"]
        or len(lock["rows"]) != len(obs["rows"])
    ):
        raise ValueError("measurement and forecast differ")
    rows = []
    for p, r in zip(lock["rows"], obs["rows"]):
        if (
            p["shape"] != r["shape"]
            or not r["verified"]
            or len(r["samples_us"]) != 7
            or not all(isfinite(t) and t > 0 for t in r["samples_us"])
        ):
            raise ValueError("invalid observation")
        rows.append(
            dict(
                shape=p["shape"],
                mode=p["schedule"]["mode"],
                workers=p["schedule"]["workers"],
                baseline_us=p["baseline_us"],
                core_us=p["core_us"],
                measured_us=median(r["samples_us"]),
                trace_match=match(p["schedule"], r["launches"]),
            )
        )
    modes = {
        m: summarize([r for r in rows if r["mode"] == m])
        for m in sorted({r["mode"] for r in rows})
    }
    overall = summarize(rows)
    passed = (
        overall["candidate"]["meets_target"]
        and all(
            v["candidate"]["p90_pct"] <= v["old"]["p90_pct"] for v in modes.values()
        )
        and all(r["trace_match"] for r in rows)
    )
    old_lock = verified(REPORT / "prefill_frozen.json")
    old_obs = verified(RAW / "prefill_holdout.json")
    if old_obs["forecast_id"] != old_lock["id"]:
        raise ValueError("historical lock mismatch")
    replay = []
    for p, r in zip(old_lock["rows"], old_obs["rows"]):
        if p["cohort"] != "holdout":
            continue
        if p["shape"] != r["shape"]:
            raise ValueError("historical shape mismatch")
        new = predict(
            shape_spec(*p["shape"]),
            runtime_path=profile or profile_path("mla_nonsplit.json"),
        )
        replay.append(
            dict(
                core_us=new["core_us"],
                baseline_us=p["core_us"],
                measured_us=median(r["samples_us"]),
            )
        )
    return dict(
        forecast_id=lock["id"],
        measurement_id=obs["id"],
        passed=passed,
        overall=overall,
        by_mode=modes,
        heads_128=summarize([r for r in rows if r["shape"][1] == 128]),
        multiwave=summarize([r for r in rows if r["workers"] > 148]),
        trace_matches=sum(r["trace_match"] for r in rows),
        historical_replay=summarize(replay),
        primitive_checks=primitive_checks(profile),
        regressions=regression(),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--raw", type=Path, default=OBS)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--out", type=Path, default=SCORE)
    a = parser.parse_args()
    if a.action == "freeze":
        persist(a.lock, forecast(a.profile))
    else:
        persist(a.out, score(a.lock, a.raw, a.profile))
