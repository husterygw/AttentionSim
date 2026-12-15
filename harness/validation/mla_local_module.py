"""Freeze, score and attribute the local DeepSeek-V3 TP1 CUDA graph protocol."""

import argparse
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.runtime import predict
from harness.calibration import mla_module
from harness.native import persist
from harness.suites.mla_local import PRIMITIVES, SUITE
from harness.validation import mla_local
from harness.validation.mla_eval import verified
from harness.validation.mla_release import LOCK, RAW, ROOT, spec

REPORTS = ROOT / "reports/b200/mla"
FORECAST = RAW / "local_module_cases.json"
OBS = RAW / "local_module_holdout.json"


def observations(folder, lock, indices):
    rows = []
    for i in indices:
        row = json.loads((folder / f"{i}.json").read_text())
        if (
            row["case"] != lock["rows"][i]
            or row["suite_id"] != lock["id"]
            or row["device"] != "NVIDIA B200"
            or row["vllm"] != "0.32.0"
            or not row["graph"]
        ):
            raise ValueError("unmatched B200 observation")
        rows.append(row)
    return rows


def primitives(folder):
    lock = verified(PRIMITIVES)
    rows = observations(folder, lock, range(len(lock["rows"])))
    obj = {"suite_id": lock["id"], "rows": rows}
    raw = RAW / "local_module_primitives.json"
    persist(raw, dict(obj, id=digest(obj)))
    persist(
        ROOT / "data/profiles/b200/mla_module_local.json",
        mla_module.build(raw, local=True),
    )


def freeze(out):
    lock = verified(SUITE)
    values = [predict(spec(c, "b200", "local"))["latency_us"] for c in lock["rows"]]
    obj = {
        "suite_id": lock["id"],
        "module_profile_id": read_profile("mla_module_local.json")["id"],
        "rows": lock["rows"],
        "forecast_us": values,
        "protocol": "native vLLM 0.32 full module",
    }
    persist(out, dict(obj, id=digest(obj)))


def score_panel(lock, raw):
    values = [predict(spec(c, "b200", "local"))["latency_us"] for c in lock["rows"]]
    result = mla_local.score_data(lock, raw, forecasts=values)
    worst = {}
    for i, (p, r) in enumerate(zip(values, raw["rows"], strict=True)):
        c = r["case"]
        key = "/".join(c[k] for k in ("phase", "compute", "cache", "gemm"))
        m = median(r["samples_us"])
        e = 100 * abs(p / m - 1)
        if key not in worst or e > worst[key]["ape_pct"]:
            worst[key] = {
                "index": i,
                "case": c,
                "predicted_us": p,
                "measured_us": m,
                "ape_pct": e,
            }
    return dict(
        result,
        geometry_suite_id=lock["suite_id"],
        profile_id=lock["module_profile_id"],
        worst=worst,
    )


def score():
    return score_panel(verified(FORECAST), verified(OBS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    freeze(ap.parse_args().out)
