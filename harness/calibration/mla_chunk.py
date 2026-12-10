"""Build stage costs from standalone probes and a frozen GEMM-Sim projection grid."""

import argparse
from pathlib import Path
from statistics import median
import numpy as np
from harness.calibration.mla_nonsplit import fit

from attention_sim.hardware.loader import digest, load, read_profile
from attention_sim.paths.mla_chunk import features
from harness.native import persist
from harness.validation.mla_eval import verified


def export_gemm(out):
    from gemm_sim.hardware import load_profile
    from gemm_sim.registry import library_prediction

    profile = load_profile("library", "b200")
    grid = {}
    for h in (1, 2, 4, 8, 16, 32, 64, 128):
        grid[str(h)] = {
            str(m): library_prediction(dict(m=m, n=h * 256, k=512), profile)[
                "prediction"
            ]["us"]
            for m in [1 << i for i in range(17)]
        }
    doc = dict(profile_id=profile["id"], grid=grid)
    persist(out, dict(doc, id=digest(doc)))


def build(raw, gemm):
    raw = verified(raw)
    gemm = verified(gemm)
    base = load()
    profile = dict(
        kind="mla_bf16_chunk",
        base_id=base["id"],
        raw_id=raw["id"],
        gemm_id=gemm["id"],
        gemm_grid=gemm["grid"],
        coefficients={},
        copy_launch_us=read_profile("mla_prefill.json")["launch_us"],
    )
    errors = {}
    for stage in raw["rows"][0]["samples_us"]:

        def point(row):
            b, h, p, q = row["shape"]
            f = features(stage, h, q, [p] * b, base["sm"], gemm["grid"])
            return f, median(row["samples_us"][stage])

        training = [
            point(row) for row in raw["rows"] if row["partition"] == "calibration"
        ]
        weights = fit([f for f, _ in training], [v for _, v in training])
        profile["coefficients"][stage] = weights
        ape = []
        for row in raw["rows"]:
            if row["partition"] == "validation":
                f, t = point(row)
                ape.append(abs(sum(f[k] * v for k, v in weights.items()) / t - 1) * 100)
        errors[stage] = dict(
            n=len(ape), p50=float(np.median(ape)), p90=float(np.percentile(ape, 90))
        )
    return dict(profile, id=digest(profile)), errors


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("gemm", "fit"))
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--raw", type=Path, default="data/raw/b200/mla/chunk_primitives.json"
    )
    ap.add_argument("--gemm", type=Path, default="data/raw/b200/mla/chunk_gemm.json")
    a = ap.parse_args()
    if a.command == "gemm":
        export_gemm(a.out)
    else:
        profile, errors = build(a.raw, a.gemm)
        persist(a.out, profile)
        print(errors)
