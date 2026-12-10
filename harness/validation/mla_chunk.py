"""Freeze before timing and score three distinct MLA extend boundaries."""

import argparse
from pathlib import Path
from statistics import median
import numpy as np
from attention_sim.hardware.loader import digest
from attention_sim.paths.mla_prefill import shape_spec
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.mla_eval import verified


def freeze(suite):
    suite = verified(suite)
    rows = []
    for item in suite["rows"]:
        b, h, p, q = item["shape"]
        spec = shape_spec(b, h, q)
        for req in spec["requests"]:
            req["past_tokens"] = p
        out = predict(spec)
        rows.append(
            dict(
                **item,
                boundary_us=out["boundary_us"],
                service_us=out["service_us"],
                schedule=out["schedule"],
            )
        )
    doc = dict(suite_id=suite["id"], profile_id=out["profile_id"], rows=rows)
    return dict(doc, id=digest(doc))


def trace_matches(schedule, kernels):
    # torch.profiler lists CUDA kernels; contiguous copies may be memcpy events.
    expected = []

    def attention(grid, splits):
        if splits > 1:
            expected.append(("prepare", None))
        expected.append(("attention", grid))
        if splits > 1:
            expected.append(("combine", None))

    suffix = schedule["suffix"]
    attention(suffix["grid"], suffix["splits"])
    for chunk, sched in zip(schedule["chunks"], schedule["history"]):
        expected.append(("gather", None))
        attention([sched["grid_x"], 1, 1], sched["reserved_splits"])
        if chunk["starts"][0] > 0:
            expected.append(("merge", None))
    expected.append(("merge", None))
    observed = []
    signatures = (
        ("flashpreparescheduler", "prepare"),
        ("flashattentionforwardsm100", "attention"),
        ("flashattentionforwardcombine", "combine"),
        ("gather_and_maybe_dequant_cache", "gather"),
        ("merge_attn_states", "merge"),
    )
    for row in kernels:
        name = row["name"].lower()
        for signature, stage in signatures:
            if signature in name:
                observed.append((stage, row["grid"] if stage == "attention" else None))
                break
    return observed == expected


def score(lock, raw):
    lock, raw = verified(lock), verified(raw)
    if raw["forecast_id"] != lock["id"] or len(raw["rows"]) != len(lock["rows"]):
        raise ValueError("unexpected holdout or timing count")
    rows = []
    for pred, obs in zip(lock["rows"], raw["rows"]):
        if pred["shape"] != obs["shape"] or pred["schedule"]["chunks"] != obs["chunks"]:
            raise ValueError("shape or history metadata mismatch")
        if set(obs["samples_us"]) != {"core", "forward_mha", "total"} or any(
            len(v) != 7 or not all(np.isfinite(t) and t > 0 for t in v)
            for v in obs["samples_us"].values()
        ):
            raise ValueError("invalid seven-group measurement")
        actual = {k: median(v) for k, v in obs["samples_us"].items()}
        delta = {k: pred["boundary_us"][k] - v for k, v in actual.items()}
        rows.append(
            dict(
                shape=obs["shape"],
                chunks=len(obs["chunks"]),
                trace_match=trace_matches(pred["schedule"], obs["launches"]),
                measured_us=actual,
                error_us=delta,
                ape={k: abs(d) / actual[k] * 100 for k, d in delta.items()},
            )
        )
    groups = dict(
        all=rows,
        single_segment=[r for r in rows if r["chunks"] == 1],
        multi_segment=[r for r in rows if r["chunks"] > 1],
        short_query=[r for r in rows if r["shape"][3] <= 128],
        long_query=[r for r in rows if r["shape"][3] > 128],
    )
    summary = {}
    for g, rs in groups.items():
        summary[g] = dict(n=len(rs), trace_matches=sum(r["trace_match"] for r in rs))
        for k in ("core", "forward_mha", "total"):
            xs = [r["ape"][k] for r in rs]
            summary[g][k] = dict(
                p50=float(np.median(xs)),
                p90=float(np.percentile(xs, 90)),
                median_abs_us=median(abs(r["error_us"][k]) for r in rs),
            )
    return dict(forecast_id=lock["id"], raw_id=raw["id"], summary=summary, rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("freeze", "score"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--suite", default="configs/suites/mla/chunk.json")
    ap.add_argument("--lock", default="reports/b200/mla/chunk_frozen.json")
    ap.add_argument("--raw", default="data/raw/b200/mla/chunk_holdout.json")
    args = ap.parse_args()
    persist(
        args.out,
        freeze(args.suite) if args.command == "freeze" else score(args.lock, args.raw),
    )
