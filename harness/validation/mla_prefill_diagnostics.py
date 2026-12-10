"""Check FA4 launch decomposition and held-out rectangular worker depth."""

from collections import Counter
import json
from statistics import median

from attention_sim.hardware.loader import read_profile, profile_path
from attention_sim.paths.mla_prefill import shape_spec
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill import RAW, REPORT, metric


def match(schedule, kernels):
    expected = []
    if schedule["prepare_grid"]:
        expected.append(("flashpreparescheduler", schedule["prepare_grid"]))
    expected.append(("flashattentionforwardsm100", schedule["grid"]))
    if schedule["combine_grid"]:
        expected.append(("flashattentionforwardcombine", schedule["combine_grid"]))
    return len(expected) == len(kernels) and all(
        name in k["name"].lower() and grid == k["grid"]
        for (name, grid), k in zip(expected, kernels)
    )


def diagnostics():
    p = read_profile("mla_prefill.json")
    depth_checks = []
    for r in json.loads((RAW / "prefill_primitives.json").read_text())["rows"]:
        if r.get("shared") and r["k"] == 7 * r["tile_n"]:
            stage = 1 if r["q"] == 127 else 2
            leaf = p["worker_us"][f"{stage}/{r['tile_n']}"][str(r["workers"])]
            estimate = p["launch_us"] + leaf["first"] + 6 * leaf["step"]
            depth_checks.append(
                dict(ape_pct=100 * abs(estimate / median(r["samples_us"]) - 1))
            )
    checks = {}
    for cohort, raw_name, lock_name in [
        ("original_trace_replay", "prefill_holdout", "prefill_frozen"),
        ("new_dispatch_confirmation", "prefill_dispatch", "prefill_dispatch_frozen"),
    ]:
        raw = verified(RAW / f"{raw_name}.json")
        lock = verified(REPORT / f"{lock_name}.json")
        if raw["forecast_id"] != lock["id"] or len(raw["rows"]) != len(lock["rows"]):
            raise ValueError("dispatch evidence mismatch")
        matches = Counter()
        cases = Counter()
        errors = []
        for r, forecast in zip(raw["rows"], lock["rows"]):
            if r["shape"] != forecast["shape"] or not r["verified"]:
                raise ValueError("invalid observation")
            if r["shape"][2] == 1:
                continue
            current = predict(
                shape_spec(*r["shape"]), runtime_path=profile_path("mla_prefill.json")
            )
            if current["core_us"] != forecast["core_us"]:
                raise ValueError("timing changed since the forecast")
            s = current["schedule"]
            if cohort == "new_dispatch_confirmation" and s != forecast["schedule"]:
                raise ValueError("dispatch changed since confirmation was locked")
            cases[s["mode"]] += 1
            matches[s["mode"]] += match(s, r["launches"])
            errors.append(
                dict(
                    ape_pct=100 * abs(current["core_us"] / median(r["samples_us"]) - 1)
                )
            )
        checks[cohort] = dict(
            measurement_id=raw["id"],
            forecast_id=lock["id"],
            cases=dict(cases),
            matches=dict(matches),
        )
        if cohort == "new_dispatch_confirmation":
            checks[cohort]["timing"] = metric(errors)
    return dict(reserved_depth_7=metric(depth_checks), **checks)


if __name__ == "__main__":
    persist(REPORT / "prefill_diagnostics.json", diagnostics())
