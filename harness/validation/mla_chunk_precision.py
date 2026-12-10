"""Freeze paired variable-length history forecasts and compare all three vLLM boundaries."""

import argparse
from pathlib import Path
from statistics import median
import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla_prefill import shape_spec
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.mla_chunk import trace_matches
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill_precision import MODES

SCALES = dict(bf16=1.0, fp8_cache=0.25, fp8_compute=1.0)
BOUNDARIES = ("core", "forward_mha", "total")


def freeze(suite):
    data = verified(suite)
    rows = []
    for item in data["rows"]:
        b, h, p, q = item["shape"]
        spec = shape_spec(b, h, q)
        for request in spec["requests"]:
            request["past_tokens"] = p
        forecasts = {}
        for mode, (compute, storage) in MODES.items():
            result = predict(
                dict(
                    spec,
                    kv_dtype=storage,
                    prefill_compute_dtype=compute,
                    kv_scale=SCALES[mode],
                )
            )
            forecasts[mode] = dict(
                us=result["boundary_us"],
                stages=result["service_us"],
                schedule=result["schedule"],
                profile_id=result["profile_id"],
            )
        rows.append(dict(shape=item["shape"], forecast=forecasts))
    doc = dict(suite_id=data["id"], rows=rows, cache_scale=SCALES)
    return dict(doc, id=digest(doc))


def ragged_trace(schedule, trace):
    expected = []

    def append_attention(mask, grid):
        expected.extend([(mask, grid), ("lse", None)])

    append_attention("causal", schedule["suffix"]["grid"])
    for chunk, part in zip(schedule["chunks"], schedule["history"], strict=True):
        expected.append(("gather", None))
        append_attention("dense", part["grid"])
        if chunk["starts"][0]:
            expected.append(("merge", None))
    expected.append(("merge", None))
    observed = []
    for event in trace:
        name = event["name"].lower()
        if "hqk192hv128separateqkv" in name:
            observed.append(("causal" if "causal" in name else "dense", event["grid"]))
        elif "cp_gather_cache" in name:
            observed.append(("gather", None))
        elif "computelsefrommd" in name:
            observed.append(("lse", None))
        elif "merge_attn_states" in name:
            observed.append(("merge", None))
    return observed == expected


def stats(vals):
    return dict(p50=median(vals), p90=float(np.percentile(vals, 90)))


def score(lock, raw):
    lock, raw = verified(lock), verified(raw)
    if raw["forecast_id"] != lock["id"] or len(lock["rows"]) != 48:
        raise ValueError("invalid paired holdout")
    rows = []
    for f, r in zip(lock["rows"], raw["rows"], strict=True):
        if f["shape"] != r["shape"] or set(r["modes"]) != set(MODES):
            raise ValueError("incomplete paired measurement")
        modes = {}
        for name, obs in r["modes"].items():
            p = f["forecast"][name]
            if obs["chunks"] != p["schedule"]["chunks"] or not np.isfinite(
                obs["max_abs"]
            ):
                raise ValueError("metadata or numerical failure")
            if set(obs["samples_us"]) != set(BOUNDARIES) or any(
                len(v) != 7 or not all(np.isfinite(t) and t > 0 for t in v)
                for v in obs["samples_us"].values()
            ):
                raise ValueError("invalid measurement")
            actual = {k: median(v) for k, v in obs["samples_us"].items()}
            check = ragged_trace if name == "fp8_compute" else trace_matches
            modes[name] = dict(
                predicted=p["us"],
                actual=actual,
                trace_match=check(p["schedule"], obs["launches"]),
                ape={k: 100 * abs(p["us"][k] / actual[k] - 1) for k in BOUNDARIES},
            )
        for mode in ("fp8_cache", "fp8_compute"):
            modes[mode]["speedup_vs_bf16"] = {
                source: {
                    k: modes["bf16"][source][k] / modes[mode][source][k]
                    for k in BOUNDARIES
                }
                for source in ("actual", "predicted")
            }
        rows.append(
            dict(
                shape=f["shape"],
                segments=len(r["modes"]["bf16"]["chunks"]),
                modes=modes,
            )
        )
    groups = {
        "all": rows,
        "multi_segment": [r for r in rows if r["segments"] > 1],
        "single_segment": [r for r in rows if r["segments"] == 1],
    }
    metrics = {
        g: {
            m: {k: stats([r["modes"][m]["ape"][k] for r in rs]) for k in BOUNDARIES}
            for m in MODES
        }
        for g, rs in groups.items()
    }
    gains = {}
    for mode in ("fp8_cache", "fp8_compute"):
        gains[mode] = {}
        for k in BOUNDARIES:
            ratios = {
                key: [
                    r["modes"]["bf16"][key][k] / r["modes"][mode][key][k] for r in rows
                ]
                for key in ("actual", "predicted")
            }
            gains[mode][k] = dict(
                actual=median(ratios["actual"]),
                predicted=median(ratios["predicted"]),
                faster=sum(v > 1 for v in ratios["actual"]),
                error=stats(
                    [
                        100 * abs(x / y - 1)
                        for x, y in zip(ratios["predicted"], ratios["actual"])
                    ]
                ),
            )
    return dict(
        forecast_id=lock["id"],
        raw_id=raw["id"],
        metrics=metrics,
        speedup=gains,
        traces={m: sum(r["modes"][m]["trace_match"] for r in rows) for m in MODES},
        rows=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("freeze", "score"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--suite", default="configs/suites/mla/chunk.json")
    ap.add_argument("--lock", default="reports/b200/mla/chunk_precision_frozen.json")
    ap.add_argument("--raw", default="data/raw/b200/mla/chunk_precision_holdout.json")
    a = ap.parse_args()
    persist(a.out, freeze(a.suite) if a.command == "freeze" else score(a.lock, a.raw))
