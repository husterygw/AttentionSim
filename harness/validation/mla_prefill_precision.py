"""Lock paired first-prompt forecasts and replay latency, speedups and numerical checks."""

import argparse
from pathlib import Path
from statistics import median
from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.mla.prefill import shape_spec
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill import SUITE, metric

MODES = {
    "bf16": ("bf16", "bf16"),
    "fp8_cache": ("bf16", "fp8"),
    "fp8_compute": ("fp8", "fp8"),
}
BOUNDARIES = ("core", "prepare_core", "total")


def freeze(out, profile=None):
    suite = verified(SUITE / "prefill_precision.json")
    rows = []
    for shape in suite["holdout"]:
        forecasts = {}
        for mode, (compute, storage) in MODES.items():
            spec = dict(
                shape_spec(*shape), prefill_compute_dtype=compute, kv_dtype=storage
            )
            pred = predict(spec, runtime_path=profile)
            forecasts[mode] = dict(
                us=pred["boundary_us"],
                schedule=pred["schedule"],
                core_profile=pred["profile_id"],
            )
        rows.append(dict(shape=shape, forecast=forecasts))
    doc = dict(
        suite_id=suite["id"],
        profile_id=read_profile("mla_ragged.json", profile)["id"],
        rows=rows,
    )
    persist(out, dict(doc, id=digest(doc)))


def duration_group(q):
    return "short" if q <= 256 else "medium" if q <= 4096 else "long"


def score(lock_path, raw_path, out):
    lock, raw = verified(lock_path), verified(raw_path)
    if raw["forecast_id"] != lock["id"]:
        raise ValueError("forecast mismatch")
    rows = []
    for f, r in zip(lock["rows"], raw["rows"], strict=True):
        if f["shape"] != r["shape"]:
            raise ValueError("shape mismatch")
        med = {
            m: {k: median(t) for k, t in r["modes"][m]["samples_us"].items()}
            for m in MODES
        }
        pred = {m: f["forecast"][m]["us"] for m in MODES}
        trace = r["modes"]["fp8_compute"]["launches"]
        matches = (
            len(trace) == 1
            and "QkvE4m3OBfloat16HQk192HV128SeparateQkvCausalVarSeqQ256Kv128PersistentContext"
            in trace[0]["name"]
            and trace[0]["grid"] == f["forecast"]["fp8_compute"]["schedule"]["grid"]
        )
        rows.append(
            dict(
                shape=r["shape"],
                measured_us=med,
                predicted_us=pred,
                fp8_grid_match=matches,
            )
        )

    def summarize(rs):
        return {
            m: {
                k: metric(
                    [
                        dict(
                            ape_pct=abs(
                                r["predicted_us"][m][k] / r["measured_us"][m][k] - 1
                            )
                            * 100
                        )
                        for r in rs
                    ]
                )
                for k in BOUNDARIES
            }
            for m in MODES
        }

    gains = {}
    for m in ("fp8_cache", "fp8_compute"):
        gains[m] = {}
        for k in BOUNDARIES:

            def ratios(key):
                return [r[key]["bf16"][k] / r[key][m][k] for r in rows]

            p, a = ratios("predicted_us"), ratios("measured_us")
            gains[m][k] = dict(
                measured_median=median(a),
                predicted_median=median(p),
                measured_faster=sum(x > 1 for x in a),
                error=metric(
                    [
                        dict(ape_pct=abs(x / y - 1) * 100)
                        for x, y in zip(p, a, strict=True)
                    ]
                ),
            )
    numeric = {}
    for m in MODES:
        checks = [r["modes"][m]["numerics"] for r in raw["rows"]]
        numeric[m] = dict(
            checked=sum(x["checked"] for x in checks),
            mismatched=sum(x["mismatched"] for x in checks),
            passed_shapes=sum(x["mismatched"] == 0 for x in checks),
            max_abs=max(x["max_abs"] for x in checks),
        )
    doc = dict(
        forecast_id=lock["id"],
        observation_id=raw["id"],
        latency=summarize(rows),
        speedup=gains,
        by_length={
            g: summarize([r for r in rows if duration_group(r["shape"][2]) == g])
            for g in ("short", "medium", "long")
        },
        fp8_grid_matches=sum(r["fp8_grid_match"] for r in rows),
        numerics=numeric,
        rows=rows,
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("out", type=Path)
    f.add_argument("--profile", type=Path)
    s = sub.add_parser("score")
    for k in ("lock", "raw", "out"):
        s.add_argument(k, type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.out, a.profile)
    else:
        score(a.lock, a.raw, a.out)
