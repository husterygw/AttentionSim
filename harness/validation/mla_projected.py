"""Freeze and score the post-RoPE projected decode boundary."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest
from attention_sim.paths.mla.decode import shape_spec
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.mla_workers import metrics, observed, differences

STAGES = ("kv_update", "q_absorb", "q_prepare", "core", "v_up", "projected_decode")


def freeze(suite):
    suite = verified(suite)
    rows = []
    for shape in suite["holdout"]:
        forecasts = {}
        for dtype in ("bf16", "fp8"):
            p = predict(
                dict(shape_spec(*shape), kv_dtype=dtype, boundary="projected_decode")
            )
            forecasts[dtype] = dict(
                us={k: p["boundary_us"][k] for k in STAGES},
                schedule=p["schedule"],
                profile_ids=[
                    p["profile_id"],
                    p["projection_profile_id"],
                    p["preparation_profile_id"],
                ],
            )
        rows.append(dict(shape=shape, forecasts=forecasts))
    doc = dict(suite_id=suite["id"], rows=rows)
    return dict(doc, id=digest(doc))


def score(lock, raw):
    lock, raw = verified(lock), verified(raw)
    if raw["forecast_id"] != lock["id"] or len(lock["rows"]) != 48:
        raise ValueError("unexpected forecast")
    rows = []
    for f, r in zip(lock["rows"], raw["rows"], strict=True):
        if f["shape"] != r["shape"]:
            raise ValueError("shape mismatch")
        modes = {}
        for dtype, forecast in f["forecasts"].items():
            obs = r["modes"][dtype]
            samples = obs["samples_us"]
            if set(samples) != set(STAGES) or any(
                len(v) != 7 or not all(isfinite(t) and t > 0 for t in v)
                for v in samples.values()
            ):
                raise ValueError("invalid timing")
            actual = {k: median(v) for k, v in samples.items()}
            pred = forecast["us"]
            share = obs["graph"]["fraction"]
            modes[dtype] = dict(
                actual_us=actual,
                predicted_us=pred,
                ape={k: 100 * abs(pred[k] / actual[k] - 1) for k in STAGES},
                projection_share_pct=100 * share["projections"],
                core_share_pct=100 * share["core"],
                schedule_mismatch=differences(
                    forecast["schedule"],
                    observed(dict(launches=obs["graph"]["core_kernels"])),
                ),
                numerics=obs["numerics"],
            )
        rows.append(dict(shape=f["shape"], modes=modes))
    groups = dict(
        all=rows,
        short_kv=[r for r in rows if r["shape"][2] <= 64],
        medium_kv=[r for r in rows if 64 < r["shape"][2] <= 4096],
        long_kv=[r for r in rows if r["shape"][2] > 4096],
        small_batch=[r for r in rows if r["shape"][0] <= 8],
        medium_batch=[r for r in rows if 8 < r["shape"][0] <= 128],
        large_batch=[r for r in rows if r["shape"][0] > 128],
    )
    summary = {}
    for name, group in groups.items():
        summary[name] = {}
        for dtype in ("bf16", "fp8"):
            items = [r["modes"][dtype] for r in group]
            summary[name][dtype] = dict(
                errors={k: metrics([it["ape"][k] for it in items]) for k in STAGES},
                median_projection_share_pct=median(
                    it["projection_share_pct"] for it in items
                ),
                median_core_share_pct=median(it["core_share_pct"] for it in items),
                schedule_matches=sum(not it["schedule_mismatch"] for it in items),
                numerical_passes=sum(it["numerics"]["misses"] == 0 for it in items),
                checked=sum(it["numerics"]["checked"] for it in items),
                misses=sum(it["numerics"]["misses"] for it in items),
            )
    return dict(forecast_id=lock["id"], raw_id=raw["id"], summary=summary, rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("freeze", "score"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--suite", default="configs/suites/mla/fp8_decode.json")
    ap.add_argument("--lock", default="reports/b200/mla/projected_frozen.json")
    ap.add_argument("--raw", default="data/raw/b200/mla/projected_holdout.json")
    a = ap.parse_args()
    persist(a.out, freeze(a.suite) if a.command == "freeze" else score(a.lock, a.raw))
