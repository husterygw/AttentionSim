"""Build independently calibrated core services and score real worker holdouts."""

import argparse
from collections import defaultdict
import gzip
import json
import re
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.sm100.worker_attention import (
    estimate,
    features,
    service_key,
    worker_block_size,
)
from harness.calibration.mla_worker_module import fit
from harness.collect.worker_attention import KDA_DECODE
from harness.native import sha
from harness.scoring import summary

VERSION = "0.32.0"
GDN_ROUTE = re.compile(r"CPDeltaRule|ChunkedKernel|packed_decode")


def read(path):
    with gzip.open(path, "rt") as source:
        return json.load(source)


def kernel_route(kind, stages):
    names = [item["kernel"] for item in stages]
    if kind == "kda":
        return tuple(
            KDA_DECODE.search(name)[0] for name in names if KDA_DECODE.search(name)
        )
    if kind == "gdn":
        if not all(GDN_ROUTE.search(name) for name in names):
            raise ValueError("unexpected GDN primitive")
        return tuple(GDN_ROUTE.search(name)[0] for name in names)
    return tuple(names)


def calibrate(raw, source_sha):
    groups, routes, shapes = defaultdict(list), defaultdict(set), set()
    for row in raw:
        case = row["case"]
        key = service_key(case)
        if row["vllm"] != VERSION or case["id"] in shapes:
            raise ValueError("unexpected or duplicated primitive calibration")
        shapes.add(case["id"])
        groups[key].append((features(case), row["latency_us"]))
        routes[key].add(kernel_route(case["kind"], row["stages"]))
    services = {}
    for key, points in sorted(groups.items()):
        fields = sorted(points[0][0])
        if len(points) < 3 * len(fields):
            continue
        coefficients = fit([([values[k] for k in fields], t) for values, t in points])
        services[key] = {
            k: v for k, v in zip(fields, coefficients, strict=True) if v > 0
        }
        if key == "gdn-prompt-single" and "state_mb" in services[key]:
            # This route always launches one request with 32 value heads.
            # Its compulsory state feature is constant per scheduler step.
            fixed_state_mb = points[0][0]["state_mb"]
            if any(x["state_mb"] != fixed_state_mb for x, _ in points):
                raise ValueError("single-request GDN state footprint changed")
            weights = services[key]
            weights["startup"] = weights.get("startup", 0) + weights.pop("state_mb") * fixed_state_mb
    return {
        "schema": 1,
        "device": "b200",
        "vllm": VERSION,
        "primitive_sha256": source_sha,
        "services": services,
        "primitive_routes": {k: sorted(v) for k, v in sorted(routes.items())},
        "verified": [],
    }


def measured(row, frozen):
    case = row["case"]
    key = service_key(case)
    if row.get("error"):
        raise ValueError(row["error"])
    if (
        row.get("vllm") != VERSION
        or row.get("audit_fast_start", False)
        or row.get("capture_max_length") != 8192
        or row.get("page_size") != worker_block_size(case["kind"], case["phase"])
        or row.get("graph_mode") != "FULL_AND_PIECEWISE"
        or len(row["samples"]) != 3
    ):
        raise ValueError("worker measurement is outside the locked configuration")
    if key == "gdn-packed":
        routes = {("packed_decode",)}
    else:
        routes = {tuple(s) for s in frozen["primitive_routes"].get(key, [])}
    times = []
    matches = 0
    for ranks in row["samples"]:
        (rank,) = ranks
        if case["phase"] == "decode" and rank["graph_launches"] != 1:
            raise ValueError("expected one CUDA graph launch in the timed worker step")
        cores = rank.get("steps", [rank["core"]])
        matches += all(
            kernel_route(case["kind"], core["timeline"]) in routes for core in cores
        )
        times.append(rank["core"]["busy_us"])
    if min(times) <= 0:
        raise ValueError("invalid GPU busy time")
    return times, matches


def direction(rows):
    """Adjacent points within a batch with one geometry variable changed."""
    groups = defaultdict(list)
    for item in rows:
        c = item["case"]
        groups["b", c["q"], c["p"]].append(item)
        groups["q", c["b"], c["p"]].append(item)
        # History length does not change the recurrent state shape.
        if c["kind"] not in {"gdn", "kda"}:
            groups["p", c["b"], c["q"]].append(item)
    resolved = correct = total = 0
    for (axis, _, _), items in groups.items():
        ordered = sorted(items, key=lambda r: r["case"][axis])
        for left, right in zip(ordered, ordered[1:]):
            y, z = left["actual_us"], right["actual_us"]
            delta = right["predicted_us"] - left["predicted_us"]
            a, b = left["samples_us"], right["samples_us"]
            total += 1
            if max(a) < min(b) or max(b) < min(a):
                resolved += 1
                correct += (z - y) * delta > 0
    return {"total": total, "resolved": resolved, "correct": correct}


def score(panel, holdout, frozen, primitive):
    by_id = {r["case"]["id"]: r for r in holdout}
    seen = {r["case"]["id"] for r in primitive}
    groups, rejected, planned, route_hits = (
        defaultdict(list),
        defaultdict(dict),
        defaultdict(int),
        defaultdict(int),
    )
    for case in panel:
        key = case["cohort"]
        planned[key] += 1
        if case["id"] in seen:
            raise ValueError("holdout geometry also present in the primitive panel")
        try:
            row = by_id[case["id"]]
            if row["case"] != case:
                raise ValueError("worker input differs from the frozen panel")
            times, matches = measured(row, frozen)
            sim = estimate(case, frozen)
            if sim["status"] != "estimated":
                raise ValueError(sim["reason"])
            route_hits[key] += matches
            groups[key].append(
                dict(
                    case=case,
                    predicted_us=sim["latency_us"],
                    actual_us=median(times),
                    samples_us=times,
                )
            )
        except (ValueError, KeyError) as error:
            rejected[key][case["id"]] = (
                str(error) if case["id"] in by_id else "worker run unavailable"
            )
    result = {}
    for key, n in sorted(planned.items()):
        rows = groups[key]
        metrics = summary(rows)
        drift = direction(rows)
        pass_time = len(rows) == n and metrics["p50"] < 15 and metrics["p90"] < 30
        pass_direction = (
            drift["resolved"] == 0 or drift["correct"] / drift["resolved"] >= 0.85
        )
        passed = pass_time and pass_direction and route_hits[key] == 3 * n
        result[key] = {
            **metrics,
            "planned": n,
            "kernel_route_matches": route_hits[key],
            "directions": drift,
            "passed": passed,
            "rejected": rejected[key],
        }
        if passed:
            frozen["verified"].append(key)
    return result


def build_and_score(panel_path, primitive_path, holdout_path):
    primitive, holdout = read(primitive_path), read(holdout_path)
    frozen = calibrate(primitive, sha(primitive_path))
    panel = json.loads(panel_path.read_text())["rows"]
    results = score(panel, holdout, frozen, primitive)
    released = {service_key(c) for c in panel if c["cohort"] in frozen["verified"]}
    for name in ("services", "primitive_routes"):
        frozen[name] = {k: v for k, v in frozen[name].items() if k in released}
    frozen["id"] = digest(frozen)
    report = {
        "profile_id": frozen["id"],
        "holdout_sha256": sha(holdout_path),
        "panel_sha256": sha(panel_path),
        "cohorts": results,
    }
    return frozen, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("primitive", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    frozen, report = build_and_score(args.panel, args.primitive, args.holdout)
    for output, data in ((args.profile, frozen), (args.report, report)):
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
