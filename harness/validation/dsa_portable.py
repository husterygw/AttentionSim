"""Freeze CPU-only predictions and score independently measured B200 native paths."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.microarch import dsa_portable as model
from attention_sim.runtime import predict
from harness.native import persist, sha
from harness.validation.dsa_prefill_core import problem
from harness.validation.dsa_prefill_indexer import RAW
from harness.validation.dsa_prefill_resource import directions
from harness.validation.dsa_resource_cases import VARIANTS, operands
from harness.validation.mla_eval import verified

ROW_AXIS = (34, 46, 63, 72, 74, 76, 109, 139, 151)
K_AXIS = (383, 384, 385, 639, 640, 641)
SKUS = ("b200", "b300", "dv100p", "dv105")


def used_shapes():
    shapes = set()
    for path in RAW.glob("*.json"):
        if "portable" in path.name and path.name != "portable_pilot_holdout.json":
            continue
        data = (
            verified(path)["rows"]
            if path.name not in ("prefill_resource_cache.json",)
            else []
        )
        if not isinstance(data, list):
            continue
        for r in data:
            if isinstance(r, dict):
                if "shape" in r and len(r["shape"]) == 2:
                    shapes.add(tuple(r["shape"]))
                if "batch" in r and "length" in r:
                    shapes.add((r["batch"], r["length"]))
    return shapes


def interventions(profile, row_axis=ROW_AXIS, k_axis=K_AXIS):
    records = []
    hw = profile["targets"]["b200"]
    for rows in row_axis:
        for k in k_axis:
            for variant in VARIANTS:
                _, _, slots = operands(rows, k, variant)
                near = float(np.mean(np.abs(np.diff(slots, axis=1)) <= 8))
                pred = model.simulate(
                    [k] * rows,
                    int(np.unique(slots).size),
                    near,
                    hw,
                    hw,
                    profile["parameters"],
                )
                records.append(
                    dict(
                        rows=rows,
                        k=k,
                        variant=variant,
                        prediction={"attention_us": pred["attention_us"]},
                    )
                )
    return records


def freeze():
    previous = used_shapes()
    profile = read_profile("dsa_portable.json")
    shapes = [
        (1, n)
        for n in (
            11,
            18,
            35,
            38,
            42,
            44,
            53,
            58,
            67,
            78,
            83,
            95,
            131,
            139,
            171,
            219,
            229,
            233,
            237,
            241,
            245,
            269,
            353,
            453,
            481,
            523,
            781,
            991,
            2081,
            2327,
            2857,
            3071,
            3761,
            4081,
            4177,
            5431,
            6983,
            8047,
        )
    ]
    shapes += [(2, 119), (3, 81), (8, 95), (15, 139), (2, 3041), (3, 2663)]
    rows = []
    for b, n in shapes:
        if (b, n) in previous:
            continue
        spec = problem(b, n)
        targets = {}
        for sku in SKUS:
            result = predict(dict(spec, model="portable", target_spec=sku))
            keys = (
                "latency_us",
                "service_us",
                "b200_latency_ratio",
                "bottleneck",
                "scenario_us",
                "sensitivity_pct",
                "attention_resources",
            )
            targets[sku] = {key: result[key] for key in keys}
        rows.append(
            dict(
                shape=[b, n],
                seed=61337 + b * 113 + n,
                targets=targets,
                baseline_us={
                    m: predict(dict(spec, model=m))["latency_us"]
                    for m in ("curve", "resource")
                },
            )
        )
    doc = dict(
        rows=rows,
        case_axes=dict(rows=list(ROW_AXIS), valid=list(K_AXIS)),
        interventions=interventions(profile),
        model_sha=sha(model.__file__),
        profile_id=profile["id"],
        gates=dict(p50_pct=15, p90_pct=30, direction_pct=85, min_decisive=20),
    )
    # Freeze predictions for replay on the previously examined intervention grid.
    pilot_axes = verified(RAW / "portable_pilot_cases.json")["rows"]
    pilot_rows = sorted({r["rows"] for r in pilot_axes})
    pilot_ks = sorted({r["k"] for r in pilot_axes})
    doc["pilot_interventions"] = interventions(profile, pilot_rows, pilot_ks)
    return dict(doc, id=digest(doc))


def score(lock, holdout, controls):
    lock, holdout, controls = map(verified, (lock, holdout, controls))
    if (
        holdout["forecast_id"] != lock["id"]
        or controls["forecast_id"] != lock["id"]
        or lock["model_sha"] != sha(model.__file__)
        or lock["profile_id"] != read_profile("dsa_portable.json")["id"]
    ):
        raise ValueError("forecast, measurement or model mismatch")
    rows = []
    errors = {"portable": [], "curve": [], "resource": []}
    for f, a in zip(lock["rows"], holdout["rows"], strict=True):
        if f["shape"] != a["shape"] or a["route"] != "sparse_mqa":
            raise ValueError("shape or kernel route mismatch")
        actual = median(a["samples_us"])
        values = dict(portable=f["targets"]["b200"]["latency_us"], **f["baseline_us"])
        for method, us in values.items():
            errors[method].append(100 * abs(us / actual - 1))
        rows.append(
            dict(
                shape=f["shape"],
                measured_us=actual,
                predicted_us={s: v["latency_us"] for s, v in f["targets"].items()},
            )
        )
    quantiles = {
        k: dict(
            zip(("p50", "p90"), map(float, np.percentile(v, [50, 90])), strict=True)
        )
        for k, v in errors.items()
    }
    directions_summary = directions(lock, controls, ROW_AXIS, K_AXIS)["summary"]
    pilot = verified(RAW / "portable_pilot_cases.json")
    pilot_rows = sorted({r["rows"] for r in pilot["rows"]})
    pilot_ks = sorted({r["k"] for r in pilot["rows"]})
    pilot_summary = directions(
        dict(interventions=lock["pilot_interventions"]), pilot, pilot_rows, pilot_ks
    )["summary"]
    all_pairs = directions_summary["all"]
    doc = dict(
        forecast_id=lock["id"],
        holdout_id=holdout["id"],
        controls_id=controls["id"],
        errors_pct=quantiles,
        directions=directions_summary,
        pilot_replay=pilot_summary,
        rows=rows,
        gates=dict(
            accuracy=quantiles["portable"]["p50"] <= 15
            and quantiles["portable"]["p90"] <= 30,
            directions=all_pairs["decisive"] >= 20
            and all_pairs["correct"] >= 0.85 * all_pairs["decisive"],
        ),
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "score"))
    parser.add_argument("out", type=Path)
    parser.add_argument("inputs", nargs="*", type=Path)
    a = parser.parse_args()
    persist(a.out, freeze() if a.action == "freeze" else score(*a.inputs))
