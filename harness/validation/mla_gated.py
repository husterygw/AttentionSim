"""Freeze native K3 module predictions, replay independently measured scores."""

import argparse
import csv
import gzip
from pathlib import Path
from statistics import median
import numpy as np
from attention_sim.hardware.loader import digest
from attention_sim.paths.mla.decode import shape_spec
from attention_sim.paths.mla.gated import HEADS, primitive_times
from attention_sim.runtime import predict
from harness.validation.mla_eval import verified
from harness.native import persist
from harness.suites.mla_suite import ROOT

RAW = ROOT / "data/raw/b200/mla"
PROFILE = ROOT / "data/profiles/b200/mla_gated.json"
REPORT = ROOT / "reports/b200/mla"


def freeze():
    catalog = ROOT / "configs/suites/ops_simu.csv.gz"
    with gzip.open(catalog, "rt") as f:
        archive = {
            (int(r["batch"]), int(r["q_heads"]), int(r["past"]) + 1): r["id"]
            for r in csv.DictReader(f)
            if r["phase"] == "generation"
            and r["q_heads"] == r["kv_heads"]
            and r["qk_dim"] == "128"
            and r["B200"] == "1"
            and r["query"] == "1"
            and r["window"] == "0"
            and r["attention_dtype"] == r["kv_dtype"] == "bfloat16"
        }
    rows = []
    for h in HEADS:
        for b, k in (
            (1, 16),
            (1, 4096),
            (4, 64),
            (4, 8192),
            (16, 512),
            (64, 64),
            (128, 128),
            (512, 32),
            (512, 64),
        ):
            shape = (b, h, k)
            pred = predict(dict(shape_spec(*shape), boundary="gated_module"))
            if pred["status"] != "estimated":
                raise ValueError((shape, pred))
            rows.append(dict(shape=list(shape), source=archive[shape], prediction=pred))
    doc = dict(
        rows=rows,
        protocol="BF16 B200 single rank, native K3 NoPE, synthetic weights, warm standard CUDA Graph",
    )
    return dict(doc, id=digest(doc))


def metrics(errors):
    return dict(
        count=len(errors),
        p50=float(np.percentile(errors, 50)),
        p90=float(np.percentile(errors, 90)),
    )


def score(lock, raw, primitives, profile):
    lock, raw, p = verified(lock), verified(raw), verified(profile)
    if raw["forecast_id"] != lock["id"] or len(raw["rows"]) != len(lock["rows"]):
        raise ValueError("holdout does not match frozen predictions")
    errors = {}
    for r in verified(primitives)["rows"]:
        if r["split"] != "test":
            continue
        b, h, _ = r["shape"]
        for s, t in primitive_times(p, b, h).items():
            errors.setdefault(s, []).append(abs(t / median(r["samples"][s]) - 1) * 100)
    rows = []
    for actual, expected in zip(raw["rows"], lock["rows"], strict=True):
        if (
            actual["shape"] != expected["shape"]
            or expected["prediction"]["profile_id"] != p["id"]
        ):
            raise ValueError("shape/profile mismatch")
        pred = expected["prediction"]
        measured = {s: median(v) for s, v in actual["samples_us"].items()}
        ape = {
            s: abs(t / measured[s] - 1) * 100
            for s, t in dict(pred["service_us"], module=pred["latency_us"]).items()
        }
        frac = actual["graph"]["fraction"]
        for trace in actual["graph"]["timelines"]:
            gate_streams = {e["stream"] for e in trace if e["stage"] == "gate_proj"}
            main_streams = {e["stream"] for e in trace if e["stage"] != "gate_proj"}
            if (
                bool(gate_streams) != (pred["projection_mode"] == "parallel")
                or gate_streams & main_streams
            ):
                raise ValueError(("gate stream mismatch", actual["shape"]))
            cores = [e["name"] for e in trace if e["stage"] == "core"]
            signature = (
                "HQk576HV512"
                if pred["core_backend"] == "trtllm-gen"
                else "split_kv_kernel_flashinfer"
            )
            if not any(signature in name for name in cores):
                raise ValueError(("core backend mismatch", actual["shape"], cores))
        if frac.get("gate_overlap", 0) > frac.get("gate_proj", 0) + 1e-8:
            raise ValueError("overlap exceeds measured gate time")
        rows.append(
            dict(
                shape=actual["shape"],
                mode=pred["projection_mode"],
                core_backend=pred["core_backend"],
                predicted_us=pred["latency_us"],
                measured_us=measured["module"],
                ape=ape,
                timeline_fraction=frac,
                numerics=actual["numerics"],
            )
        )
    groups = {}
    for key, sub in dict(
        all=rows,
        parallel=[r for r in rows if r["mode"] == "parallel"],
        fused=[r for r in rows if r["mode"] == "fused"],
        short=[r for r in rows if r["shape"][2] <= 64],
        short_parallel=[
            r for r in rows if r["mode"] == "parallel" and r["shape"][2] <= 64
        ],
        short_fused=[r for r in rows if r["mode"] == "fused" and r["shape"][2] <= 64],
        long=[r for r in rows if r["shape"][2] >= 4096],
    ).items():
        stages = sorted(set.intersection(*(set(r["ape"]) for r in sub)))
        groups[key] = dict(
            errors={s: metrics([r["ape"][s] for r in sub]) for s in stages},
            median_fraction={
                s: median(r["timeline_fraction"][s] for r in sub)
                for s in sorted(
                    set.intersection(*(set(r["timeline_fraction"]) for r in sub))
                )
            },
        )
    return dict(
        forecast_id=lock["id"],
        primitives={s: metrics(v) for s, v in errors.items()},
        groups=groups,
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("profile", "freeze", "score"))
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    from harness.calibration.mla_gated import build

    if a.action == "profile":
        result = build(RAW / "gated_primitives.json")
    elif a.action == "freeze":
        result = freeze()
    else:
        result = score(
            REPORT / "gated_frozen.json",
            RAW / "gated_holdout.json",
            RAW / "gated_primitives.json",
            PROFILE,
        )
    persist(a.out, result)
