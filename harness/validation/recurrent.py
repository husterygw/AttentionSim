"""Offline RM19 audit. Worker, isolated controls and archive coverage are distinct."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, read_profile
from attention_sim import predict
from attention_sim.paths.delta.recurrent import RECIPES, STATE
from harness.native import persist
from harness.validation.dsa_resource import percentiles
from harness.validation.recurrent_panel import GDN_NATIVE, NATIVE, OPTIONS, WORKER, forecast, lock, spec
from harness.validation.worker_paged_decode import compare, direction_summary
from microbench.recurrent_cache import freeze

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/b200/resource/recurrent"


def read(name):
    return json.loads((RAW / (name + ".json")).read_text())


def verify_worker(doc, heads):
    if doc["runner"] != "V2":
        raise ValueError("unexpected runner")
    conv, state = doc["layout"]
    (page,) = doc["specs"].values()
    width = 128 * (3 * heads if doc["family"] == "kda" else 32 + heads)
    if (
        state["dtype"] != "torch.float32"
        or conv["dtype"] != "torch.bfloat16"
        or state["shape"][1:] != [heads, 128, 128]
        or conv["shape"][1:] != [3, width]
        or state["stride"][1:] != [16384, 128, 1]
        or conv["stride"][1:] != [width, 1]
        or state["stride"][0] * 4 != page["bytes_per_page"]
        or page["block_size"] != 8192
        or conv["stride"][0] * 2 != page["bytes_per_page"]
    ):
        raise ValueError("unexpected state layout")


def verify_case(row, result):
    g = result["geometry"]
    launch = dict(grid=g["grid"], block=g["block"])
    launch.update({"registers per thread": g["registers"], "shared memory": g["shared_bytes"]})
    if result["backend"] not in row["kernel"] or row["launch"] != launch:
        raise ValueError("kernel or physical launch mismatch")
    if result["execution"] == "vllm_worker":
        slots = row["slots"]
        b = g["batch"]
        if (
            len(slots) != g["graph_batch"]
            or len(set(slots[:b])) != b
            or min(slots[:b]) <= 0
            or any(slots[b:])
        ):
            raise ValueError("state alias or non-null graph padding")
    for key in ("logical_read_bytes", "logical_write_bytes"):
        if result["traffic"][key] != g["streams"] * STATE:
            raise ValueError("logical state conservation failure")


def errors(rows, model):
    values = [100 * abs(row[model] / row["actual"] - 1) for row in rows if row[model] is not None]
    return dict(count=len(values), **percentiles(values)) if values else dict(count=0)


def audit(doc, worker, confirm):
    family = doc["family"]
    default = 96 if family == "kda" else 32
    if doc["profile_id"] != read_profile("recurrent_resource.json")["id"] or doc["vllm"] != "0.32.0":
        raise ValueError("measurement or profile version mismatch")
    if worker:
        verify_worker(doc, default)
    else:
        checks = doc["checks"]
        if tuple(x["heads"] for x in checks) != RECIPES[family].heads or any(
            not r["reserved_slot_unchanged"]
            or len(r["max_abs_output_error"]) != 2
            or not all(0 <= x < 0.012 for x in r["max_abs_output_error"])
            for r in checks
        ):
            raise ValueError("missing two-step FP64 reference or sentinel failure")
    if confirm and doc["forecast_id"] != lock(family, worker):
        raise ValueError("confirmation forecast changed")
    groups = defaultdict(list)
    data = {}
    for row in doc["rows"]:
        h, b = row.get("heads", default), row["batch"]
        past = row.get("past", 96)
        if confirm and past != 96:
            raise ValueError("unexpected confirmation length")
        samples = {"worker": row["samples_us"]} if worker else row["samples_us"]
        for mode, values in samples.items():
            key = (h, b, mode)
            if key in data or len(values) != 5 or not all(isfinite(v) and v > 0 for v in values):
                raise ValueError("duplicate or incomplete samples")
            result, times = forecast(family, h, b, mode, past)
            verify_case(row, result)
            if result["state_versions"] != {str(i): past + 1 for i in range(b)}:
                raise ValueError("state version mismatch")
            actual = median(values)
            s = result["service_us"]
            groups[mode].append(
                dict(
                    heads=h,
                    batch=b,
                    actual=actual,
                    **times,
                    parameters=result["calibrated_parameters"],
                    without_compute=s["fill"] + max(s["l2"], s["hbm"], s.get("warp_issue", 0)),
                    without_issue=s["fill"] + max(s["l2"], s["hbm"], s["compute"]),
                    without_hbm=s["fill"] + max(s["l2"], s["compute"], s.get("warp_issue", 0)),
                )
            )
            data[key] = (values, times)
    if confirm:
        expected = (
            {(default, b, "worker") for b in WORKER}
            if worker
            else {
                (h, b, m)
                for h in RECIPES[family].heads
                for b in (GDN_NATIVE if family == "gdn" else NATIVE)
                for m in ("hot", "cold", "rotating")
            }
        )
        if set(data) != expected:
            raise ValueError("confirmation panel incomplete")
    elif not worker:
        expected = {(h, b, "hot") for h, b in doc["archive"]["shapes"]}
        if not expected <= data.keys():
            raise ValueError("archive coverage incomplete")
    pairs = []
    for (h, b, m), (values, times) in data.items():
        targets = [("batch", (h, 2 * b, m))]
        if not worker:
            targets.append(("heads", (2 * h, b, m)))
        if m == "hot":
            targets.extend([("eviction", (h, b, "cold")), ("rotation", (h, b, "rotating"))])
        for axis, dest in targets:
            if dest not in data:
                continue
            other, pred = data[dest]
            keys = [k for k in times if times[k] is not None and pred[k] is not None]
            contrast = compare(values, other, {k: times[k] for k in keys}, {k: pred[k] for k in keys})
            pairs.append(dict(axis=axis, before=[h, b, m], after=list(dest), **contrast))
    scores = {}
    for mode, rows in groups.items():
        metrics = {
            k: errors(rows, k)
            for k in ("resource", "legacy", "without_compute", "without_issue", "without_hbm")
        }
        p = metrics["resource"]
        count = [r["parameters"] for r in rows]
        scores[mode] = dict(
            **metrics, parameter_range=[min(count), max(count)], latency_pass=p["p50"] < 15 and p["p90"] < 30
        )
    directions = {
        axis: direction_summary([p for p in pairs if p["axis"] == axis], "resource")
        for axis in sorted({p["axis"] for p in pairs})
    }
    overall = direction_summary(pairs, "resource")
    return dict(
        raw_id=digest(doc),
        forecast_id=doc.get("forecast_id"),
        groups=scores,
        direction=overall,
        axes=directions,
        pairs=pairs,
        predictions=dict(groups),
        passed=all(p["latency_pass"] for p in scores.values()) and overall["passed"],
    )


def score():
    tile = read_profile("recurrent_resource.json")
    if tile["evidence"] != digest(read("probes")) or freeze(read("cache")) != read_profile(
        "recurrent_cache.json"
    ):
        raise ValueError("calibration evidence changed")
    from microbench.recurrent_warp import freeze as freeze_warp

    if freeze_warp(read("warp")) != read_profile("recurrent_warp.json"):
        raise ValueError("warp probe evidence changed")
    padding = read("padding")
    if (
        {(x["family"], x["b"], x["graph_batch"]) for x in padding}
        != {(f, b, m) for f in RECIPES for b, m in [(3, 4), (5, 8), (17, 24)]}
        or len(padding) != 6
        or any(
            x["active_match_steps"] != 2
            or not x["unselected_unchanged"]
            or x["scratch_changed"] != (x["family"] == "kda")
            for x in padding
        )
    ):
        raise ValueError("padding state mismatch")
    results = {}
    for family in RECIPES:
        for worker in (True, False):
            for confirm in (False, True):
                name = family + ("_worker" if worker else "_native") + ("_confirm" if confirm else "")
                doc = read(name)
                if doc["family"] != family:
                    raise ValueError("family mismatch")
                results[name] = audit(doc, worker, confirm)
                if not worker and not confirm:
                    results[name]["archive_shapes"] = len(doc["archive"]["shapes"])
                    results[name]["reference"] = doc["checks"]
    scenarios = {}
    for family, heads in [("kda", 96), ("gdn", 32)]:
        problem = spec(family, heads, 32, "worker")
        scenarios[family] = {
            sku: predict(dict(problem, target_spec=sku), options=OPTIONS)["latency_us"]
            for sku in ("b200", "b300", "dv100p", "dv105")
        }
    body = dict(
        padding_checks=padding,
        panels=results,
        scenario_us=scenarios,
        counter_id=digest(read("counters")),
        worker_passed=all(results[f + "_worker_confirm"]["passed"] for f in RECIPES),
    )
    return dict(body, id=digest(body))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    report = score()
    for name, panel in report["panels"].items():
        print(name, panel["passed"], panel["direction"], panel["axes"])
        for mode, item in panel["groups"].items():
            print(mode, item["resource"], item["legacy"], item["parameter_range"])
    if args.out:
        persist(args.out, report)
