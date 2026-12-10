"""Score frozen predictions against the observed route and both measurement boundaries."""

import json
from math import isclose
from pathlib import Path
from statistics import median

from attention_sim.paths import sm100 as vllm_b200
from attention_sim.hardware.loader import load
from harness.frozen import is_published
from harness.native import sha
from harness.scoring import summary


def load_json(file):
    return Path(file).read_text()


def matches(a, b):
    if type(a) is float and type(b) is float:
        return isclose(a, b, rel_tol=1e-13, abs_tol=1e-13)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    return a == b


def observed(row):
    if (
        row["backend"] == "FLASHINFER"
        and row["variant"] == "FlashInferTrtllmAPIDecode.trtllm-gen"
    ):
        return "trtllm_gen_decode"
    if row["backend"] == "FLASHINFER" and row["variant"] == "TRTLLMPrefill":
        return "trtllm_prefill"
    return row["backend"] + "/" + row["variant"]


def score(suite_file, frozen_file, raw_file, profile_path=None):
    suite = json.loads(load_json(suite_file))
    frozen = json.loads(load_json(frozen_file))
    raw = json.loads(load_json(raw_file))
    model = vllm_b200
    profile = model.runtime_profile(profile_path)
    base = load()
    if (
        frozen["suite_sha256"] != sha(suite_file)
        or frozen["profile_id"] != profile["id"]
        or frozen["base_id"] != base["id"]
        or (frozen["solver_sha256"] != sha(model.__file__) and not is_published(frozen_file))
        or raw["suite_sha256"] != sha(suite_file)
        or sha(frozen_file) not in (raw["frozen_sha256"], raw.get("baseline_sha256"))
    ):
        raise ValueError("invalid holdout provenance")
    locked = {r["id"]: r for r in frozen["rows"]}
    actual = {r["id"]: r for r in raw["rows"]}
    ids = [r["id"] for r in suite["holdout"]]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or len(frozen["rows"]) != len(ids)
        or len(raw["rows"]) != len(ids)
        or set(locked) != set(ids)
        or set(actual) != set(ids)
    ):
        raise ValueError("incomplete or duplicate holdout")
    data = []
    errors = []
    grid_ok = grid_n = route_ok = verified = 0
    for case in suite["holdout"]:
        key = case["id"]
        pred = locked[key]
        if not matches(
            pred,
            dict(
                id=key,
                **model.estimate(case["shape"], case["window"], base, profile),
            ),
        ):
            raise ValueError("solver predictions differ from freeze")
        obs = actual[key]
        if any(
            obs[k] != case[k] for k in ("shape", "phase", "window", "archive_backend")
        ):
            raise ValueError("altered measurement inputs")
        if "error" in obs:
            errors.append(dict(id=key, error=obs["error"]))
            continue
        path = observed(obs)
        route_ok += int(path == pred["route"])
        passed = obs["correctness"]["outputs"]["vllm"]["passed"]
        verified += int(passed)
        if not passed:
            errors.append(dict(id=key, error="numerical", detail=obs["correctness"]))
        measured_grid = None
        kernel = None
        if "core" in obs:
            fmha = [
                k for k in obs["core"]["launches"] if k["symbol"].startswith("fmha")
            ]
            if len(fmha) == 1:
                measured_grid = fmha[0]["grid"]
                kernel = fmha[0]["symbol"]
                grid_n += 1
                grid_ok += int(measured_grid == pred["grid"])
        if not passed:
            continue
        for k in ("core", "combined"):
            if k not in obs:
                continue
            samples = obs[k]["samples_us"]
            if len(samples) != 7 or min(samples) <= 0:
                raise ValueError("bad timing samples")
            data.append(
                dict(
                    id=key,
                    phase=case["phase"],
                    shape=case["shape"],
                    window=case["window"],
                    boundary=k,
                    observed=path,
                    predicted=pred["route"],
                    actual_us=median(samples),
                    predicted_us=pred[k + "_us"],
                    observed_grid=measured_grid,
                    predicted_grid=pred["grid"],
                    kernel=kernel,
                )
            )
    groups = {}
    for key in ("core", "combined"):
        groups[key] = {
            phase: summary(
                [
                    r
                    for r in data
                    if r["boundary"] == key and (phase == "all" or r["phase"] == phase)
                ]
            )
            for phase in ("all", "context", "generation")
        }
    return dict(
        raw_sha256=sha(raw_file),
        frozen_sha256=sha(frozen_file),
        total=len(ids),
        verified=verified,
        route_correct=route_ok,
        grid_correct=grid_ok,
        grid_observed=grid_n,
        groups=groups,
        errors=errors,
        rows=data,
    )


if __name__ == "__main__":
    import sys

    out = score(*sys.argv[1:4], *sys.argv[5:])
    Path(sys.argv[4]).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
