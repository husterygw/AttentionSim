"""Freeze only stage-level measurements, with geometry-disjoint validation."""

import argparse
from pathlib import Path
from statistics import median
import numpy as np

from attention_sim.hardware.loader import digest, load, read_profile
from attention_sim.microarch.mla_chunk_precision import features
from harness.calibration.mla_nonsplit import fit
from harness.native import persist
from harness.validation.mla_eval import verified


def build(raw):
    data = verified(raw)
    base = load()
    coefficients, errors = {}, {}
    for stage in data["rows"][0]["samples_us"]:
        train, check = [], []
        for row in data["rows"]:
            b, h, p, q = row["shape"]
            point = (
                features(stage, h, q, [p] * b, base["sm"]),
                median(row["samples_us"][stage]),
            )
            (train if row["partition"] == "calibration" else check).append(point)
        coef = fit([f for f, _ in train], [v for _, v in train])
        coefficients[stage] = coef
        ape = [
            100 * abs(sum(f[k] * v for k, v in coef.items()) / t - 1) for f, t in check
        ]
        errors[stage] = dict(
            n=len(ape), p50=median(ape), p90=float(np.percentile(ape, 90))
        )
    profile = dict(
        kind="mla_e4m3_chunk",
        base_id=base["id"],
        chunk_id=read_profile("mla_chunk.json")["id"],
        ragged_id=read_profile("mla_ragged.json")["id"],
        raw_id=data["id"],
        coefficients=coefficients,
    )
    return dict(profile, id=digest(profile)), errors


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    prof, errors = build(args.raw)
    persist(args.out, prof)
    print(errors)
