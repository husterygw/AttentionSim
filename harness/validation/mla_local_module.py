"""Freeze, score and attribute the local DeepSeek-V3 TP1 CUDA graph protocol."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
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
FORECAST = REPORTS / "local_module_frozen.json"
OBS = RAW / "local_module_holdout.json"
TRACE = RAW / "local_module_trace.json.gz"
TAIL = RAW / "local_module_tail_trace.json.gz"


def diagnostic_indices():
    rows = verified(LOCK)["rows"]
    keep = set()
    for phase in ("context", "generation"):
        geoms = sorted(
            {
                (c["b"] * c["q"], c["h"], c["q"] + c["p"], c["b"], c["q"], c["p"])
                for c in rows
                if c["phase"] == phase
            }
        )
        for i in (0, 8, 15, 23):
            _, h, _, b, q, p = geoms[i]
            keep.add((b, h, q, p))
    return [
        i
        for i, c in enumerate(rows)
        if tuple(c[k] for k in ("b", "h", "q", "p")) in keep
    ]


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


def freeze():
    lock = verified(SUITE)
    values = [predict(spec(c, "b200", "local"))["latency_us"] for c in lock["rows"]]
    obj = {
        "suite_id": lock["id"],
        "module_profile_id": read_profile("mla_module_local.json")["id"],
        "rows": lock["rows"],
        "forecast_us": values,
        "protocol": "native vLLM 0.32 full module",
    }
    persist(FORECAST, dict(obj, id=digest(obj)))


def score_panel(lock, raw):
    result = mla_local.score_data(lock, raw)
    worst = {}
    for i, (p, r) in enumerate(zip(lock["forecast_us"], raw["rows"], strict=True)):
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


def regression():
    lock, raw = verified(LOCK), verified(mla_local.LOCAL_RAW)
    values = [predict(spec(c, "b200", "local"))["latency_us"] for c in lock["rows"]]
    result = mla_local.score_data(lock, raw, forecasts=values)
    return dict(
        result,
        role="regression_on_previous_local_measurements",
        measurement_lock_id=lock["id"],
        forecast_id=digest(values),
        profile_id=read_profile("mla_module_local.json")["id"],
    )


def store_trace(folder, path, lock, indices):
    rows = observations(folder, lock, indices)
    obj = {"indices": indices, "rows": rows}
    with path.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(dict(obj, id=digest(obj)), separators=(",", ":")).encode(),
                mtime=0,
            )
        )


def timeline(row):
    events = row["timeline"]
    times = Counter()
    end = overlap = idle = 0.0
    for e in events:
        stage = e["stage"]
        name = e["kernel"].lower()
        if stage == "unmatched" and ("fmha" in name or "flashattentionforward" in name):
            stage = "core"
        elif (
            row["case"]["phase"] == "generation"
            and (stage == "core" or stage == "unmatched")
            and "cat" in name
        ):
            stage = "q_prepare"
        start, duration = e["start_us"], e["duration_us"]
        times[stage] += duration
        idle += max(0, start - end)
        overlap += max(0, min(start + duration, end) - start)
        end = max(start + duration, end)
    # Durations may overlap even on a single stream (programmatic dependent launches).
    times.update(
        {
            "idle": idle,
            "overlap": -overlap,
            "profile_to_event": median(row["samples_us"]) - end,
        }
    )
    return times


def attribution(path=TRACE):
    with gzip.open(path, "rt") as f:
        obj = json.load(f)
    if obj.pop("id") != digest(obj):
        raise ValueError("trace digest mismatch")
    records = []
    summary = defaultdict(lambda: defaultdict(list))
    for i, row in zip(obj["indices"], obj["rows"], strict=True):
        c = row["case"]
        actual = timeline(row)
        old, new = (
            predict(spec(c, "b200", proto))["service_us"]
            for proto in ("native", "local")
        )
        stages = {}
        for k in sorted(actual.keys() | old.keys() | new.keys()):
            previous, current, measured = old.get(k, 0), new.get(k, 0), actual[k]
            stages[k] = {
                "baseline_us": previous,
                "local_us": current,
                "trace_us": measured,
                "baseline_residual_us": measured - previous,
                "local_residual_us": measured - current,
            }
        for k in ("q_a_layernorm", "kv_a_layernorm", "rotary_emb"):
            summary[c["phase"]][k].append(stages[k]["baseline_residual_us"])
        m = median(row["samples_us"])
        if abs(sum(actual.values()) - m) > 1e-5:
            raise ValueError("timeline accounting mismatch")
        summary[c["phase"]]["total"].append(m - sum(old.values()))
        records.append(
            {
                "index": i,
                "case": c,
                "event_us": m,
                "local_us": sum(new.values()),
                "stages": stages,
            }
        )
    return {
        "trace_id": digest(obj),
        "rows": records,
        "mean_baseline_residual_us": {
            phase: {k: sum(v) / len(v) for k, v in grouped.items()}
            for phase, grouped in summary.items()
        },
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action",
        choices=(
            "primitives",
            "freeze",
            "score",
            "diagnostic-indices",
            "tail-indices",
            "trace",
            "tail",
        ),
    )
    ap.add_argument("--work", type=Path)
    ap.add_argument(
        "--out", type=Path, help="fresh destination for a repeated holdout collection"
    )
    a = ap.parse_args()
    if a.action == "primitives":
        primitives(a.work)
    elif a.action == "freeze":
        freeze()
    elif a.action == "score":
        raw = mla_local.collect(a.work, verified(FORECAST))
        report = score_panel(verified(FORECAST), raw)
        persist(a.out / OBS.name if a.out else OBS, raw)
        persist((a.out or REPORTS) / "release_score.json", report)
        if not a.out:
            persist(REPORTS / "local_module_regression_score.json", regression())
    elif a.action == "diagnostic-indices":
        print(*diagnostic_indices())
    elif a.action == "trace":
        store_trace(a.work, TRACE, verified(LOCK), diagnostic_indices())
        persist(REPORTS / "local_module_attribution_score.json", attribution())
    else:
        indices = sorted({r["index"] for r in score()["worst"].values()})
        if a.action == "tail-indices":
            print(*indices)
        else:
            store_trace(a.work, TAIL, verified(FORECAST), indices)
            persist(REPORTS / "local_module_tail_score.json", attribution(TAIL))
