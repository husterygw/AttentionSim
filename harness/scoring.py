"""Score previously frozen predictions; report directional resolution explicitly."""

import json
from pathlib import Path
from statistics import median
from math import sqrt
import numpy as np
from attention_sim.problem import Problem, from_shape
from attention_sim.solvers.event_sim import predict
from attention_sim.microarch.service_curve import curve
from .native import sha


def summary(rows):
    if not rows:
        return dict(n=0)
    apes = [100 * abs(r["predicted_us"] / r["actual_us"] - 1) for r in rows]
    return dict(
        n=len(rows),
        p50=float(np.percentile(apes, 50)),
        p90=float(np.percentile(apes, 90)),
        median_absolute_us=median(
            abs(r["predicted_us"] - r["actual_us"]) for r in rows
        ),
        worst=rows[int(np.argmax(apes))],
    )


def directions(suite, rows, observed):
    ranks = {tuple(r["shape"]): r for r in rows}
    samples = {tuple(r["shape"]): r["samples_us"] for r in observed}
    correct = resolved = resolved_correct = 0
    details = []
    for i, j in suite["interventions"]:
        a, b = (tuple(suite["fixed_holdout"][n]) for n in (i, j))
        pred = ranks[b]["predicted_us"] - ranks[a]["predicted_us"]
        obs = ranks[b]["actual_us"] - ranks[a]["actual_us"]
        sign_ok = bool(pred * obs > 0)
        # Nonoverlapping central windows, conservative descriptive noise filter.
        significant = np.percentile(samples[a], 90) < np.percentile(
            samples[b], 10
        ) or np.percentile(samples[b], 90) < np.percentile(samples[a], 10)
        correct += sign_ok
        resolved += int(significant)
        resolved_correct += int(significant and sign_ok)
        details.append(
            dict(
                a=i,
                b=j,
                predicted_delta_us=pred,
                measured_delta_us=obs,
                resolved=bool(significant),
                correct=sign_ok,
            )
        )

    def wilson(k, n):
        if not n:
            return None
        z = 1.959964
        f = k / n
        a = f + z * z / (2 * n)
        b = z * sqrt((f * (1 - f) + z * z / (4 * n)) / n)
        scale = 1 + z * z / n
        return [max(0.0, (a - b) / scale), min(1.0, (a + b) / scale)]

    return dict(
        n=len(details),
        correct=correct,
        resolved=resolved,
        resolved_correct=resolved_correct,
        wilson95=wilson(correct, len(details)),
        resolved_wilson95=wilson(resolved_correct, resolved),
        rows=details,
    )


def validate(profile, raw, suite_path, native_file="fixed.json", frozen_file=None):
    raw = Path(raw)
    suite = json.loads(Path(suite_path).read_text())
    load = lambda name: json.loads((raw / name).read_text())
    fixed = load(native_file)
    if fixed["suite_sha256"] != sha(suite_path):
        raise ValueError("holdout suite provenance mismatch")
    binaries = load("inventory.json")["kernels"]
    if any(
        fixed["binaries"][r] != binaries[r]["binary_sha256"]
        for r in ("prefill", "decode")
    ):
        raise ValueError("fixed binary differs from inventory")
    if len(fixed["rows"]) != len(suite["fixed_holdout"]) or {
        tuple(r["shape"]) for r in fixed["rows"]
    } != {tuple(s) for s in suite["fixed_holdout"]}:
        raise ValueError("incomplete holdout")

    def score(r):
        if not r["verified"]:
            raise ValueError("unverified output")
        p = Problem.parse(r["problem"] if "problem" in r else from_shape(r["shape"]))
        estimate = predict(p, profile)
        return dict(
            route=estimate["route"],
            shape=r.get("shape", r.get("problem")),
            actual_us=r["us"],
            predicted_us=estimate["latency_us"],
        )

    rows = [score(r) for r in fixed["rows"]]
    if frozen_file:
        from attention_sim.solvers import event_sim as solver
        from .frozen import is_published

        frozen = json.loads(Path(frozen_file).read_text())
        if (
            frozen["profile_id"] != profile["id"]
            or frozen["suite_sha256"] != sha(suite_path)
            or (frozen["solver_sha256"] != sha(solver.__file__) and not is_published(frozen_file))
            or {tuple(r["shape"]): r["us"] for r in frozen["rows"]}
            != {tuple(r["shape"]): r["predicted_us"] for r in rows}
        ):
            raise ValueError("predictions differ from frozen record")
    compound = {}
    for mode in ("primitive", "stats", "common"):
        result = []
        for r in load(mode + ".json")["rows"]:
            if r["split"] != "holdout":
                continue
            route = r["route"]
            params = profile["routes"][route]
            n = sum(r["shape"][3:]) // params["tile_k"]
            c = r["shape"][1]
            prefix = "" if mode == "primitive" else mode + "_"
            pred = curve(
                {
                    blocks: val[prefix + "setup_us"] + val[prefix + "step_us"] * n
                    for blocks, val in params["pipe"].items()
                },
                c,
            )
            result.append(
                dict(
                    route=route, shape=r["shape"], actual_us=r["us"], predicted_us=pred
                )
            )
        compound[mode] = summary(result)
    return dict(
        profile_id=profile["id"],
        suite_sha256=sha(suite_path),
        frozen_predictions_sha256=sha(frozen_file) if frozen_file else None,
        fixed=summary(rows),
        by_route={
            r: summary([i for i in rows if i["route"] == r])
            for r in sorted(set(i["route"] for i in rows))
        },
        paged=summary([score(r) for r in load("paged_holdout.json")["rows"]]),
        backend_cross_schedule=summary(
            [score(r) for r in load("backend.json")["rows"]]
        ),
        backend_rows=[score(r) for r in load("backend.json")["rows"]],
        compounds=compound,
        interventions=directions(suite, rows, fixed["rows"]),
        rows=rows,
    )
