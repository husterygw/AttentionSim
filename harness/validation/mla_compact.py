"""Compare smaller primitive-only BMM and partial service representations."""

import json
from math import ceil
from statistics import median

import numpy as np

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.mla_worker import estimate, partial_time
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.mla.projected import projection_times
from harness.native import persist
from harness.validation.mla_archive import stats
from harness.validation.mla_confirmation import RAW, ROOT
from harness.validation.mla_eval import verified


def bmm_candidate():
    raw = verified(RAW / "projected_primitives.json")
    train = [r for r in raw["rows"] if r["partition"] == "calibration"]
    tables = {}
    for stage in ("q_absorb", "v_up"):
        groups = {}
        for h in sorted({r["heads"] for r in train}):
            vals = {
                r["tokens"]: median(r["samples_us"][stage])
                for r in train
                if r["heads"] == h
            }
            pts = {n: vals[n] for n in (min(vals), max(vals))}
            while True:
                err, n = max((abs(curve(pts, k) / v - 1), k) for k, v in vals.items())
                if err <= 0.15:
                    break
                pts[n] = vals[n]
            groups[str(h)] = {str(n): v for n, v in sorted(pts.items())}
        tables[stage] = groups
    return dict(projection_us=tables)


def partial_features(heads, splits):
    # One BF16 vector + two FP32 statistics per split, and one full output row.
    return [1.0, heads * (1032 * splits + 1024) / 1e6]


def partial_candidate():
    rows = json.loads((RAW / "worker_io.json").read_text())["rows"]
    coeff = {}
    for kind in ("publish", "reduce"):
        train = [r for r in rows if r["kind"] == kind and r["heads"] != 8 * r["tile"]]
        a = np.array([partial_features(r["heads"], r["splits"]) for r in train])
        launch = read_profile("mla_worker.json")["launch_us"]
        y = np.array([median(r["samples_us"]) - launch for r in train])
        w = 1 / np.maximum(1, y)
        x = np.linalg.lstsq(a * w[:, None], y * w, rcond=None)[0].clip(0)
        coeff[kind] = x.tolist()
    return coeff


def build():
    from attention_sim.hardware.loader import digest
    from harness.native import sha

    obj = dict(
        kind="mla_compact",
        device="b200",
        **bmm_candidate(),
        partial=partial_candidate(),
        sources={
            n: sha(RAW / n) for n in ("worker_io.json", "projected_primitives.json")
        },
    )
    return dict(obj, id=digest(obj))


def score():
    candidate = bmm_candidate()
    old = read_profile("mla_projected.json")

    def knots(p):
        return sum(
            len(pts) for by in p["projection_us"].values() for pts in by.values()
        )

    rows = verified(RAW / "projected_primitives.json")["rows"]
    check = [
        (r["tokens"], r["heads"], r["samples_us"])
        for r in rows
        if r["partition"] == "validation"
    ]
    # Same BMM geometry can recur for different KV lengths. Report distinct BMM inputs.
    obs = {}
    for r in verified(RAW / "confirm_decode.json")["rows"]:
        b, h, _ = r["case"]["shape"]
        for s, v in r["result"]["bmm"].items():
            obs.setdefault((b, h), {}).setdefault(s, []).extend(v)
    sets = {
        "reserved": check,
        "native_confirm": [(b, h, x) for (b, h), x in obs.items()],
    }
    bmm = {}
    for name, measurements in sets.items():
        for label, pr in (("released", old), ("compact", candidate)):
            for stage in candidate["projection_us"]:
                bmm[f"{name}/{label}/{stage}"] = stats(
                    [
                        (projection_times(pr, b, h)[stage], median(x[stage]))
                        for b, h, x in measurements
                    ]
                )
    co = partial_candidate()
    partial = {}
    probe = json.loads((RAW / "worker_io.json").read_text())["rows"]
    for d, profile in (("bf16", "mla_worker.json"), ("fp8", "mla_fp8_worker.json")):
        p = read_profile(profile)
        for kind in co:
            rs = [r for r in probe if r["kind"] == kind and r["heads"] == 8 * r["tile"]]
            partial[f"{kind}/reserved"] = stats(
                [
                    (
                        np.dot(co[kind], partial_features(r["heads"], r["splits"]))
                        + p["launch_us"],
                        median(r["samples_us"]),
                    )
                    for r in rs
                ]
            )
        pairs = {"released": [], "compact": []}
        for row in verified(RAW / "confirm_decode.json")["rows"]:
            b, h, k = row["case"]["shape"]
            r = estimate(b, h, k, 148, load(), p)
            s = r["schedule"]
            qt = s["head_tile"]
            n = s["splits"]
            released = row["case"]["forecast"][d]
            t = released
            if n > 1:
                heads = b * ceil(h / qt) * qt
                t += sum(
                    np.dot(co[kind], partial_features(heads, n))
                    - partial_time(p, kind, qt, heads, n)
                    for kind in co
                )
            actual = median(row["result"][d]["us"])
            pairs["released"].append((released, actual))
            pairs["compact"].append((t, actual))
        for name, v in pairs.items():
            partial[f"{d}/{name}/core"] = stats(v)
    return dict(
        bmm_knots=dict(released=knots(old), compact=knots(candidate)),
        bmm=bmm,
        partial_coefficients=co,
        partial=partial,
        scope="Ablation on historical withheld BMM primitives and native H128 confirmation; partial fit uses BF16 isolated probes with 8*tile head rows excluded; shared physical BF16 partial layout in both precisions.",
    )


if __name__ == "__main__":
    persist(ROOT / "reports/b200/mla/compact_score.json", score())
