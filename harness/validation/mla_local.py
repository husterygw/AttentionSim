"""Validate native vLLM 0.32 full-layer graphs with the released predictor."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from harness.native import persist
from harness.validation.mla_acceptance import direction
from harness.validation.mla_archive import stats
from harness.validation.mla_confirmation import RAW, ROOT
from harness.validation.mla_eval import verified
from harness.validation.mla_release import LOCK

LOCAL_RAW = RAW / "release_local032.json"
PRIMARY = ROOT / "reports/b200/mla/local_validation_score.json"
VERSION = "0.32.0"
PROTOCOL = "TP1, synthetic weights, vLLM DeepseekV2MLAAttention.forward, warm CUDA graph, median of seven samples of eight forwards, microseconds"


def collect(work, lock=None):
    lock = verified(LOCK) if lock is None else lock
    rows = [
        json.loads((work / f"{i}.json").read_text()) for i in range(len(lock["rows"]))
    ]
    obj = {"forecast_id": lock["id"], "protocol": PROTOCOL, "rows": rows}
    return dict(obj, id=digest(obj))


def score_data(lock, raw, *, forecasts=None):
    source = lock.get("measurement_lock_id", lock["id"])
    if raw["forecast_id"] not in (source, lock["id"]) or raw["protocol"] != PROTOCOL:
        raise ValueError("wrong panel or measurement protocol")
    if forecasts is None:
        from attention_sim.runtime import predict
        from harness.validation.mla_release import spec

        forecasts = [
            predict(spec(c, "b200", "local"))["latency_us"] for c in lock["rows"]
        ]
    groups = defaultdict(list)
    pairs = defaultdict(dict)
    directions = defaultdict(list)
    backends = defaultdict(int)
    for c, t, r in zip(
        lock["rows"],
        forecasts,
        raw["rows"],
        strict=True,
    ):
        if (
            r["case"] != c
            or r["suite_id"] != raw["forecast_id"]
            or r["vllm"].split("+")[0] != VERSION
            or r["device"] != "NVIDIA B200"
            or r["graph"] is not True
        ):
            raise ValueError(
                "expected matched, local vLLM 0.32 B200 full-layer CUDA graph"
            )
        backend = (
            "FLASHINFER_MLA"
            if c["phase"] == "generation"
            else "TRTLLM_RAGGED"
            if c["compute"] == "fp8"
            else "FLASH_ATTN"
        )
        projection = {
            "bf16": "UnquantizedLinearMethod",
            "fp8_block": "Fp8LinearMethod",
            "nvfp4": "ModelOptLinearMethod",
        }[c["gemm"]]
        if (
            r["backend"] != backend
            or r["projection"] != projection
            or r["cache_dtype"] != ("auto" if c["cache"] == "bf16" else "fp8_e4m3")
            or (c["gemm"] == "fp8_block" and "+quant_fp8" not in r["custom_ops"])
        ):
            raise ValueError(
                "local observation does not match the frozen execution path"
            )
        samples = r["samples_us"]
        if len(samples) != 7 or not all(isfinite(x) and x > 0 for x in samples):
            raise ValueError("invalid CUDA graph timing")
        a = median(samples)
        group = "/".join(c[k] for k in ("phase", "compute", "cache", "gemm"))
        for key in (c["phase"], group):
            groups[key].append((t, a))
        pairs[tuple(c[k] for k in ("phase", "b", "h", "q", "p", "compute", "cache"))][
            c["gemm"]
        ] = (t, a)
        backends[c["phase"] + "/" + r["backend"]] += 1
    for key, v in pairs.items():
        p, m = v["bf16"]
        for g in ("fp8_block", "nvfp4"):
            o, n = v[g]
            directions[key[0] + "/" + g].append((p, o, m, n))
    errors = {k: stats(v) for k, v in sorted(groups.items())}
    cohorts = [v for k, v in errors.items() if "/" in k]
    return {
        "role": "primary_local_measurement",
        "device": "NVIDIA B200",
        "vllm": VERSION,
        "protocol": PROTOCOL,
        "forecast_id": lock["id"],
        "raw_id": raw["id"],
        "measurements": len(raw["rows"]),
        "cohorts": len(cohorts),
        "passed": all(v["passed"] for v in cohorts),
        "passed_cohorts": sum(v["passed"] for v in cohorts),
        "backends": dict(sorted(backends.items())),
        "errors": errors,
        "interventions": {k: direction(v) for k, v in sorted(directions.items())},
    }


def score():
    return dict(
        score_data(verified(LOCK), verified(LOCAL_RAW)),
        role="local_validation",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument(
        "--out", type=Path, help="write a fresh raw panel and score in this directory"
    )
    a = p.parse_args()
    raw = collect(a.work)
    report = dict(score_data(verified(LOCK), raw), role="local_validation")
    persist(a.out / LOCAL_RAW.name if a.out else LOCAL_RAW, raw)
    persist(a.out / PRIMARY.name if a.out else PRIMARY, report)
