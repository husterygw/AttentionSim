"""Compress per-head-count BMM service curves, using isolated BMM times only."""

import argparse
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest, load
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.mla_projected import projection_times
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.mla_workers import metrics


def anchors(measured):
    points = {n: measured[n] for n in (min(measured), max(measured))}
    while True:
        error, n = max(
            (abs(curve(points, n) / actual - 1), n) for n, actual in measured.items()
        )
        if error <= 0.06:
            return {str(n): points[n] for n in sorted(points)}
        points[n] = measured[n]


def build(raw):
    data = verified(raw)
    train = [r for r in data["rows"] if r["partition"] == "calibration"]
    check = [r for r in data["rows"] if r["partition"] == "validation"]
    if {(r["heads"], r["tokens"]) for r in train} & {
        (r["heads"], r["tokens"]) for r in check
    }:
        raise ValueError("overlapping BMM geometries")
    profiles = {}
    for stage in ("q_absorb", "v_up"):
        profiles[stage] = {
            str(h): anchors(
                {
                    r["tokens"]: median(r["samples_us"][stage])
                    for r in train
                    if r["heads"] == h
                }
            )
            for h in sorted({r["heads"] for r in train})
        }
    doc = dict(
        kind="mla_bf16_head_bmm",
        device="b200",
        base_id=load()["id"],
        raw_id=data["id"],
        projection_us=profiles,
    )
    errs = {s: [] for s in profiles}
    for r in check:
        pred = projection_times(doc, r["tokens"], r["heads"])
        for s, t in pred.items():
            errs[s].append(100 * abs(t / median(r["samples_us"][s]) - 1))
    return dict(doc, id=digest(doc)), {s: metrics(x) for s, x in errs.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    profile, report = build(args.raw)
    persist(args.out, profile)
    print(report)
