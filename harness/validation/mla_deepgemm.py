"""Fit an isolated projection floor and test disjoint native generation geometries."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import deepgemm as mla_deepgemm, resident as mla_resident
from harness.native import persist
from harness.validation.mla_confirmation import RAW, ROOT
from harness.validation.mla_eval import verified
from harness.validation.mla_module import pred

LOCK = ROOT / "reports/b200/mla/deepgemm_frozen.json"


def build():
    raw = verified(RAW / "projection_primitives.json")
    x = []
    y = []
    for r in raw["rows"]:
        c = r["case"]
        h = c["h"]
        m = c["q"]
        if c["gemm"] != "fp8_block":
            continue
        for key, n, k in (
            ("fused_qkv_a_proj", 2112, 7168),
            ("q_b_proj", 192 * h, 1536),
            ("o_proj", 7168, 128 * h),
            ("mla_attn.kv_b_proj", 256 * h, 512),
        ):
            x.append(mla_deepgemm.features(m, n, k))
            y.append(median(r["primitive_us"][key]))
    x = np.array(x)
    y = np.array(y)
    best = None
    for ratio in np.geomspace(0.01, 100, 121):
        a = (
            np.stack((x[:, 0], x[:, 1], np.maximum(x[:, 2], ratio * x[:, 3])), axis=1)
            / y[:, None]
        )
        for include in ((0, 1, 2), (0, 2), (1, 2), (2,)):
            coeff = np.zeros(3)
            coeff[list(include)] = np.linalg.lstsq(
                a[:, include], np.ones(len(y)), rcond=None
            )[0]
            if min(coeff) < 0:
                continue
            err = np.mean((a @ coeff - 1) ** 2)
            if best is None or err < best[0]:
                best = (err, [*coeff, coeff[-1] * ratio])
    obj = dict(raw_id=raw["id"], coefficients=best[1])
    return dict(obj, id=digest(obj))


def freeze():
    p = build()
    persist(ROOT / "data/profiles/b200/mla_deepgemm.json", p)
    rows = []
    times = []
    for i in range(20):
        b = (1, 2, 4, 8, 16)[i % 5]
        h = (8, 16, 32, 64, 128)[(i + i // 5) % 5]
        k = (79, 439, 2711, 7127)[i // 5]
        for cache in ("bf16", "fp8"):
            c = dict(
                split="deepgemm_blind",
                phase="generation",
                b=b,
                h=h,
                q=1,
                p=k - 1,
                cache=cache,
                compute="bf16",
                gemm="fp8_block",
            )
            first = pred(c, "b200")
            resident = mla_resident.correct(first, b, h, 1, c["gemm"], "b200")
            native = mla_deepgemm.correct(resident, b, h, 1, "b200")
            rows.append(c)
            times.append(
                dict(
                    native=native["latency_us"],
                    resident=resident["latency_us"],
                    library=first["latency_us"],
                )
            )
    obj = dict(rows=rows, forecasts=times, profile_id=p["id"])
    persist(LOCK, dict(obj, id=digest(obj)))


def score():
    from harness.validation.mla_archive import stats

    lock = verified(LOCK)
    raw = verified(RAW / "deepgemm_confirmation.json")
    if raw["forecast_id"] != lock["id"]:
        raise ValueError("unmatched forecast")
    groups = {}
    for f, c, r in zip(lock["forecasts"], lock["rows"], raw["rows"], strict=True):
        if c != r["case"] or r["suite_id"] != lock["id"] or not r["graph"]:
            raise ValueError("unmatched timing")
        for name, t in f.items():
            groups.setdefault(c["cache"] + "/" + name, []).append(
                (t, r["archive_protocol_us"])
            )
    return dict(
        errors={k: stats(v) for k, v in groups.items()},
        forecast_id=lock["id"],
        raw_id=raw["id"],
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action", choices=("freeze", "score"))
    a.add_argument("--work", type=Path)
    args = a.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        lock = verified(LOCK)
        obj = dict(
            forecast_id=lock["id"],
            rows=[
                json.loads((args.work / f"{i}.json").read_text())
                for i in range(len(lock["rows"]))
            ],
        )
        persist(RAW / "deepgemm_confirmation.json", dict(obj, id=digest(obj)))
        persist(ROOT / "reports/b200/mla/deepgemm_score.json", score())
