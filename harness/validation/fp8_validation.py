"""Build a static E4M3 profile, freeze paired forecasts, then score against local replay."""

import json
from pathlib import Path
from statistics import median
from collections import Counter
import numpy as np
from attention_sim.paths.sm100 import fp8_kv
from attention_sim.paths import sm100 as vllm_b200
from attention_sim.hardware.loader import load, digest
from harness.frozen import is_published
from harness.native import sha, persist
from harness.scoring import summary
from harness.validation.vllm_score import matches


def build(raw, out, *, waves_path=None):
    raw = Path(raw)
    files = [raw / "fp8_primitives.json", raw / "fp8_tiles.json"]
    ops, tiles = [json.loads(f.read_text()) for f in files]
    if ops["device"] != tiles["device"]:
        raise ValueError("calibration used different devices")
    profile = dict(
        format="e4m3fn",
        device=ops["device"],
        sources={p.name: sha(p) for p in files},
        bf16_profile_id=vllm_b200.runtime_profile(waves_path)["id"],
        quant_q={},
        update={},
        kv_read={},
        tile_ratio={},
    )
    for r in ops["rows"]:
        val = median(r["samples_us"])
        name = r["probe"]
        if name == "quant_q":
            profile[name][str(r["head_vectors"])] = val
        else:
            group = r["ctas"] if name == "kv_read" else r["kv_heads"]
            profile[name].setdefault(str(group), {})[str(r["tokens"])] = val
    cells = {}
    for r in tiles["rows"]:
        cells.setdefault((r["phase"], r["ctas"], r["steps"]), {})[
            r["dtype"], r["kind"]
        ] = median(r["samples_us"])
    for (phase, c, n), obs in cells.items():

        def critical(dtype):
            return max(obs[dtype, "pipe"], obs[dtype, "stats"])

        profile["tile_ratio"].setdefault(phase, {}).setdefault(str(c), {})[str(n)] = (
            critical("fp8") / critical("bf16")
        )
    profile["id"] = digest(profile)
    persist(out, profile)


def predictions(suite, profile=None):
    suite = Path(suite)
    base = load()
    waves = vllm_b200.runtime_profile()
    fp = fp8_kv.load(profile)
    rows = []
    for r in json.loads(suite.read_text())["holdout"]:
        args = r["shape"], r["window"], base, waves
        rows.append(
            dict(**r, bf16=vllm_b200.estimate(*args), fp8=fp8_kv.estimate(*args, fp))
        )
    return dict(
        suite_sha256=sha(suite),
        base_id=base["id"],
        bf16_profile_id=waves["id"],
        fp8_profile_id=fp["id"],
        bf16_solver_sha256=sha(vllm_b200.__file__),
        fp8_solver_sha256=sha(fp8_kv.__file__),
        rows=rows,
    )


def freeze(suite, out, profile=None):
    persist(out, predictions(suite, profile))


def metrics(rows):
    values = summary(rows)
    return {k: v for k, v in values.items() if k != "worst"}


def score(suite, lock, measurement, out, profile=None):
    raw = json.loads(Path(measurement).read_text())
    frozen = json.loads(Path(lock).read_text())
    expected = predictions(suite, profile)
    if (
        raw["suite_sha256"] != sha(suite)
        or raw["frozen_sha256"] != sha(lock)
        or raw["partition"] != "holdout"
    ):
        raise ValueError("inconsistent measurement provenance")
    # Re-evaluate the CPU estimator and allow only rounding from Python versions.
    source_fields = {"bf16_solver_sha256", "fp8_solver_sha256"} if is_published(lock) else set()
    if any(expected[k] != frozen[k] for k in expected if k != "rows" and k not in source_fields) or len(
        frozen["rows"]
    ) != len(expected["rows"]):
        raise ValueError("inconsistent prediction provenance")
    if any(not matches(a, b) for a, b in zip(frozen["rows"], expected["rows"])):
        raise ValueError("changed frozen predictions")
    actual = {r["id"]: r for r in raw["rows"]}
    ids = {r["id"] for r in expected["rows"]}
    if len(raw["rows"]) != len(ids) or set(actual) != ids:
        raise ValueError("incomplete paired measurements")
    data = []
    invalid = []
    grid_hits = tile_hits = path_hits = 0
    for pred in frozen["rows"]:
        key = pred["id"]
        r = actual[key]
        if any(r[k] != pred[k] for k in ("shape", "window", "phase")):
            raise ValueError("different geometry")
        observations = r["measurements"]
        if not all(obs["check"]["passed"] for obs in observations.values()):
            invalid.append(key)
            continue
        for name, obs in observations.items():
            path = [
                e for e in obs["core"]["launches"] if e["symbol"].startswith("fmha")
            ]
            plan = pred[name]
            path_hits += int(
                len(path) == 1
                and obs["backend"] == "FLASHINFER"
                and ("ForGen" in path[0]["symbol"])
                == (plan["route"] == "trtllm_gen_decode")
                and ("QkvE4m3" if name == "fp8" else "QkvBfloat16") in path[0]["symbol"]
            )
            if len(path) == 1:
                grid_hits += int(path[0]["grid"] == plan["grid"])
                tile_hits += int(
                    f"Q{plan['q_tile']}Kv{plan['kv_tile']}" in path[0]["symbol"]
                )
        for bound in ("core", "combined"):
            row = dict(
                id=key,
                phase=r["phase"],
                shape=r["shape"],
                window=r["window"],
                boundary=bound,
            )
            for name in ("bf16", "fp8"):
                times = observations[name][bound]["samples_us"]
                if len(times) != 7 or not all(np.isfinite(x) and x > 0 for x in times):
                    raise ValueError("invalid samples")
                row[name] = dict(
                    actual_us=median(times), predicted_us=pred[name][bound + "_us"]
                )
            ratios = [
                a / b
                for a, b in zip(
                    observations["bf16"][bound]["samples_us"],
                    observations["fp8"][bound]["samples_us"],
                )
            ]
            lo, hi = map(float, np.percentile(ratios, [10, 90]))
            row["speedup"] = dict(
                actual=row["bf16"]["actual_us"] / row["fp8"]["actual_us"],
                predicted=row["bf16"]["predicted_us"] / row["fp8"]["predicted_us"],
                p10=lo,
                p90=hi,
                direction="faster"
                if lo > 1
                else "slower"
                if hi < 1
                else "within_noise",
            )
            data.append(row)
    groups = {}
    for bound in ("core", "combined"):
        for phase in ("context", "generation", "all"):
            sub = [
                r
                for r in data
                if r["boundary"] == bound and (phase == "all" or phase == r["phase"])
            ]
            entry = {k: metrics([r[k] for r in sub]) for k in ("bf16", "fp8")}
            ss = [r["speedup"] for r in sub]
            entry["speedup"] = metrics(
                [dict(actual_us=v["actual"], predicted_us=v["predicted"]) for v in ss]
            )
            entry["speedup"].pop("median_absolute_us", None)
            if ss:
                resolved = [v for v in ss if v["direction"] != "within_noise"]
                entry["speedup"].update(
                    median_actual=median(v["actual"] for v in ss),
                    median_predicted=median(v["predicted"] for v in ss),
                    directions=dict(Counter(v["direction"] for v in ss)),
                    correct_resolved=sum(
                        (v["actual"] - 1) * (v["predicted"] - 1) > 0 for v in resolved
                    ),
                    n_resolved=len(resolved),
                )
            groups.setdefault(bound, {})[phase] = entry
    persist(
        out,
        dict(
            measurement_sha256=sha(measurement),
            lock_sha256=sha(lock),
            total=len(actual),
            invalid_pairs=invalid,
            correct_routes=path_hits,
            correct_grids=grid_hits,
            correct_tiles=tile_hits,
            groups=groups,
            rows=data,
        ),
    )


if __name__ == "__main__":
    import sys

    {"build": build, "freeze": freeze, "score": score}[sys.argv[1]](*sys.argv[2:])
