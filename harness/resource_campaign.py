"""Collect detached B200 resource probes, freeze predictions and score native holdouts."""

import argparse
from collections import defaultdict
import csv
from ctypes import CDLL, byref, c_int
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from attention_sim.problem import Problem, from_shape
from attention_sim import Options, predict
from attention_sim.hardware.resource import load_resource
from harness.native import arguments, parse, persist, sha
from harness.scoring import summary


ROOT = Path(__file__).resolve().parents[1]
ROUTES = ("prefill", "decode")
HOLDOUT = {
    "prefill": [(b, 32, g, q, 0) for b in (1, 2) for g in (1, 8, 32)
                for q in (193, 385, 641, 1025)],
    "decode": [(b, 32, g, 1, k - 1) for b in (1, 5) for g in (1, 8, 32)
               for k in (769, 1537, 6145, 24577)],
}
CACHE_PAIRS = {
    "prefill": [s for s in HOLDOUT["prefill"] if s[3] in (193, 641)],
    "decode": [s for s in HOLDOUT["decode"] if s[4] + 1 in (769, 6145)],
}
READY_HOLDOUT = {
    "prefill": [(b, h, g, q + 16, p) for b, h, g, q, p in HOLDOUT["prefill"]],
    "decode": [(b, h, g, q, p + 64) for b, h, g, q, p in HOLDOUT["decode"]],
}
READY_CACHE_PAIRS = {
    "prefill": [(b, h, g, q + 16, p) for b, h, g, q, p in CACHE_PAIRS["prefill"]],
    "decode": [(b, h, g, q, p + 64) for b, h, g, q, p in CACHE_PAIRS["decode"]],
}
RESIDENCY = {
    "prefill": [(b, 1, 1, 193, 0) for b in (147, 148, 149)],
    "decode": [(b, 1, 1, 1, 255) for b in (147, 148, 149)],
}


def _device():
    return dict(
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        gpus=subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,uuid,name,driver_version,clocks.sm,clocks.mem,temperature.gpu",
            "--format=csv,noheader",
        ], text=True).splitlines(),
    )


def collect_inventory(build, out):
    runtime = CDLL("/usr/local/cuda/lib64/libcudart.so")
    # cudaDeviceAttr values are defined in CUDA's driver_types.h.
    attributes = {}
    for name, number in (("sm_count", 16), ("l2_bytes", 38),
                         ("shared_bytes_per_sm", 81), ("registers_per_sm", 82)):
        result = c_int()
        if runtime.cudaDeviceGetAttribute(byref(result), number, 0):
            raise RuntimeError(f"CUDA could not read {name}")
        attributes[name] = result.value
    kernels = {}
    for route in ROUTES:
        binary = build / route
        body = _native_sass(binary)
        kernels[route] = dict(
            binary_sha256=sha(binary), sass_sha256=sha256(body.encode()).hexdigest(),
            instructions={label: body.count(label)
                          for label in ("UTCHMMA", "UTMA", "LDGSTS", "MUFU.EX2")},
        )
    persist(out, dict(device=_device(), cuda_attributes=attributes, kernels=kernels))


def _native_sass(binary):
    sass = subprocess.check_output(["/usr/local/cuda/bin/cuobjdump", "-sass", str(binary)],
                                   text=True)
    matches = [body for body in re.split(r"(?m)^\s*Function : ", sass)
               if "Fmha" in body.splitlines()[0] and "UTCHMMA" in body]
    if len(matches) != 1:
        raise ValueError(f"expected one fixed CUTLASS native kernel in {binary}")
    return matches[0]


def _batch(binary, shapes, verified, cache=None, *, record_rejections=False):
    env = os.environ.copy()
    env.pop("ATTENTION_SIM_CACHE_PROTOCOL", None)
    if cache:
        env["ATTENTION_SIM_CACHE_PROTOCOL"] = cache
    rows = []
    while len(rows) < len(shapes):
        pending = shapes[len(rows):]
        inputs = "\n".join(" ".join(arguments(binary, s, verified)) for s in pending) + "\n"
        run = subprocess.run(
            [str(binary), "--batch"], input=inputs, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1200,
        )
        blocks = re.findall(r"BEGIN_CASE(.*?)END_CASE", run.stdout, re.S)
        if run.returncode or len(blocks) != len(pending):
            if not record_rejections or len(blocks) == len(pending) or "BEGIN_CASE" not in run.stdout:
                raise RuntimeError(f"{binary.name} failed: {run.stdout[-2500:]}")
            # The driver exits on the first bad case. Preserve the failure
            # and complete the remaining cases with their original shapes.
            blocks.append(run.stdout.rsplit("BEGIN_CASE", 1)[1])
        rows.extend(_read_cases(pending, blocks, verified, record_rejections))
    return rows


def _read_cases(shapes, blocks, verified, record_rejections):
    rows = []
    for shape, block in zip(shapes, blocks):
        if record_rejections and ("[FAIL]" in block or "[OK]" not in block):
            rows.append(dict(shape=shape, verified=False,
                             diagnostic=block[-1500:].strip()))
            continue
        row = parse(block, shape, verified)
        phase = {
            name: [int(ns), int(count)]
            for name, ns, count in re.findall(r"^phase_ns (\w+) (\d+) (\d+)$", block, re.M)
        }
        if phase:
            # Clock windows are the measurements here. The instrumented graph
            # duration includes tracing and is never used as a calibration target.
            row = dict(shape=shape, smem_bytes=row["smem_bytes"], phase_ns=phase)
        rows.append(row)
    return rows


def _probe_cases(route, instrumented):
    tile = 128 if route == "prefill" else 64
    if instrumented:
        groups = {"train": ((1, 32, 148), (8,)), "holdout": ((8, 80), (16,))}
        profiles = (256,) if route == "prefill" else (1,)
    else:
        groups = {"train": ((1, 8, 32, 148), (4, 12, 32)),
                  "holdout": ((4, 16, 64), (8, 24))}
        profiles = (64, 128, 256) if route == "prefill" else (1, 4, 32)
    for split, (bins, loops) in groups.items():
        for geometry in profiles:
            for ctas in bins:
                for steps in loops:
                    q = geometry if route == "prefill" else 1
                    h = ctas if route == "prefill" else ctas * geometry
                    yield (1, h, ctas, q, steps * tile - q), dict(
                        split=split, ctas=ctas, steps=steps, geometry=geometry,
                    )


def _csv(binary):
    result = subprocess.check_output([str(binary)], text=True, timeout=600)
    return list(csv.DictReader(result.splitlines()))


def collect_probes(build, out):
    rows, binaries = [], {}
    for route in ROUTES:
        for mode in ("pipe", "stats", "common", "resource_pipe", "resource_stats"):
            binary = build / f"{route}_{mode}"
            binaries[binary.name] = sha(binary)
            cases = list(_probe_cases(route, mode.startswith("resource")))
            measured = _batch(binary, [shape for shape, _ in cases], False)
            for row, (_, tags) in zip(measured, cases):
                if mode.startswith("resource") and not row.get("phase_ns"):
                    raise ValueError(f"missing phase trace in {binary.name}")
                rows.append(dict(row, **tags, route=route, probe=mode))
    binaries.update({name: sha(build / name) for name in ("stream", "primitives", *ROUTES)})
    persist(out, dict(
        device=_device(), binaries=binaries, probes=rows,
        stream=_csv(build / "stream"), scalar=_csv(build / "primitives"),
    ))


def freeze(profile, out, suite="initial"):
    options = Options(model="resource")
    rows = []
    evidence = load_resource(profile)
    full, pairs = (HOLDOUT, CACHE_PAIRS) if suite == "initial" else (READY_HOLDOUT, READY_CACHE_PAIRS)
    for route in ROUTES:
        for shape in full[route] + RESIDENCY[route]:
            conditions = ("wave",) if shape in RESIDENCY[route] else ("warm",)
            if shape in pairs[route]:
                conditions += ("warmed", "evicted")
            for cache in conditions:
                spec = from_shape(shape)
                spec["cache"] = "cold" if cache == "evicted" else "warm"
                new = predict(spec, hardware=profile, options=options)
                rows.append(dict(
                    shape=shape, route=route, cache=cache, status=new["status"],
                    reason=new.get("reason"), predicted_us=new.get("latency_us"),
                    traffic=new.get("traffic"),
                    limiting_resource=new.get("dominant"),
                ))
    persist(out, dict(
        profile_sha256=sha(profile),
        suite=suite,
        binaries={route: evidence["provenance"]["binaries"][route] for route in ROUTES},
        rows=rows,
    ))


def collect_holdout(build, predictions, out):
    frozen = json.loads(predictions.read_text())
    rows, binaries = [], {}
    cases = defaultdict(list)
    for row in frozen["rows"]:
        cases[row["route"], row["cache"]].append(row["shape"])
    for (route, cache), shapes in cases.items():
        binary = build / route
        binaries[route] = sha(binary)
        if binaries[route] != frozen["binaries"][route]:
            raise ValueError(f"{route} binary differs from the frozen native recipe")
        for row in _batch(binary, shapes, True, cache if cache in ("warmed", "evicted") else None,
                          record_rejections=True):
            rows.append(dict(row, route=route, cache=cache))
    persist(out, dict(device=_device(), binaries=binaries, prediction_sha256=sha(predictions), rows=rows))


def _counter_group(binary, shapes, cache, target):
    metrics = ("dram__bytes_read.sum", "lts__t_sectors_op_read.sum",
               "launch__grid_size", "launch__waves_per_multiprocessor")
    inputs = "\n".join(" ".join(arguments(binary, s, False)) for s in shapes) + "\n"
    subprocess.run([
        "/usr/local/cuda/bin/ncu", "--cache-control", "none", "--clock-control", "none",
        "--profile-from-start", "off", "--kernel-name-base", "demangled",
        "--kernel-name", "regex:.*Fmha.*", "--launch-count", str(len(shapes)),
        "--csv", "--page", "raw", "--print-units", "base", "--log-file", str(target),
        "--metrics", ",".join(metrics), str(binary), "--batch",
    ], env=dict(os.environ, ATTENTION_SIM_CACHE_PROTOCOL=cache), check=True,
        input=inputs, text=True, stdout=subprocess.DEVNULL, timeout=600)
    with target.open() as stream:
        rows = [r for r in csv.DictReader(line for line in stream if line.startswith('"'))
                if r["ID"].isdigit()]
    if len(rows) != len(shapes) or any(not row.get(name) for row in rows for name in metrics):
        raise ValueError(f"unexpected Nsight Compute records: {target}")
    return [{name: float(row[name].replace(",", "")) for name in metrics} for row in rows]


def collect_counters(build, predictions, out):
    rows = []
    frozen = json.loads(predictions.read_text())
    counter_binaries = {}
    with TemporaryDirectory() as folder:
        for route in ROUTES:
            if sha(build / route) != frozen["binaries"][route]:
                raise ValueError(f"{route} counter binary differs from the frozen recipe")
            driver = build / f"{route}_resource_counters"
            if _native_sass(driver) != _native_sass(build / route):
                raise ValueError(f"{route} counter driver changes native SASS")
            counter_binaries[route] = sha(driver)
            for cache in ("warmed", "evicted"):
                shapes = [
                    tuple(row["shape"]) for row in frozen["rows"]
                    if row["route"] == route and (
                        row["cache"] == cache or (cache == "warmed" and row["cache"] == "wave")
                    )
                ]
                metrics = _counter_group(driver, shapes, cache, Path(folder) / f"{route}-{cache}.csv")
                for shape, sample in zip(shapes, metrics):
                    timing_cache = "wave" if shape in RESIDENCY[route] else cache
                    rows.append(dict(route=route, shape=shape, cache=timing_cache, metrics=sample))
    persist(out, dict(device=_device(), prediction_sha256=sha(predictions), rows=rows,
                      binaries=frozen["binaries"], counter_binaries=counter_binaries))


def score(predictions, actual, out, counters=None):
    observed = json.loads(actual.read_text())
    prediction_sha = sha(predictions)
    if observed["prediction_sha256"] != prediction_sha:
        raise ValueError("holdout measurement requires its original frozen predictions")

    def key(row):
        return tuple(row["shape"]), row["cache"]

    frozen = json.loads(predictions.read_text())
    pair_cases = {
        route: [tuple(row["shape"]) for row in frozen["rows"]
                if row["route"] == route and row["cache"] == "warmed"] for route in ROUTES
    }
    if observed["binaries"] != frozen["binaries"]:
        raise ValueError("measured kernels differ from the frozen native recipe")
    expected = {key(row): row for row in frozen["rows"]}
    measured = {key(row): row for row in observed["rows"]}
    if measured.keys() != expected.keys():
        raise ValueError("incomplete holdout")
    measured_counters = {}
    if counters is not None:
        counter_doc = json.loads(counters.read_text())
        if counter_doc["binaries"] != frozen["binaries"]:
            raise ValueError("counter measurement requires the same frozen kernels")
        measured_counters = {key(row): row["metrics"] for row in counter_doc["rows"]}
        counter_cases = {key(row) for row in frozen["rows"] if row["cache"] != "warm"}
        if measured_counters.keys() != counter_cases:
            raise ValueError("counter measurement does not cover the paired shapes")
    rows, skipped = [], []
    for item, row in expected.items():
        obs = measured[item]
        if row["status"] != "estimated" or not obs["verified"]:
            skipped.append(dict(row, measured_verified=obs["verified"],
                                diagnostic=obs.get("diagnostic")))
            continue
        rows.append(dict(row, actual_us=obs["us"], samples_us=obs["samples_us"],
                         counters=measured_counters.get(item)))
    warm = [row for row in rows if row["cache"] == "warm"]
    statuses = {key(row): row for row in rows}
    pairs = []

    def performance_pair(before, after):
        before_range = np.percentile(before["samples_us"], (10, 90))
        after_range = np.percentile(after["samples_us"], (10, 90))
        resolved = bool(before_range[1] < after_range[0] or after_range[1] < before_range[0])
        obs_delta = after["actual_us"] - before["actual_us"]
        pred_delta = after["predicted_us"] - before["predicted_us"]
        return dict(resolved=resolved, actual_delta_us=obs_delta, predicted_delta_us=pred_delta,
                    **(dict(legacy_delta_us=after["legacy_us"] - before["legacy_us"]) if "legacy_us" in before else {}),
                    correct=obs_delta * pred_delta > 0)

    for route in ROUTES:
        for shape in pair_cases[route]:
            hot = statuses.get((shape, "warmed"))
            cold = statuses.get((shape, "evicted"))
            if not hot or not cold:
                continue
            counter = "dram__bytes_read.sum"
            hbm_changed = None
            if hot["counters"] and cold["counters"]:
                hbm_changed = bool(cold["counters"][counter] > hot["counters"][counter])
            pairs.append(dict(shape=shape, route=route, kind="cache",
                              dram_reads_increased=hbm_changed, **performance_pair(hot, cold)))
        for before_shape, after_shape in zip(RESIDENCY[route], RESIDENCY[route][1:]):
            before = statuses.get((before_shape, "wave"))
            after = statuses.get((after_shape, "wave"))
            if before and after:
                pairs.append(dict(route=route, kind="residency", before_shape=before_shape,
                                  after_shape=after_shape, dram_reads_increased=None,
                                  **performance_pair(before, after)))

    def direction(group):
        resolved = [p for p in group if p["resolved"]]
        return dict(
            pairs=len(group), resolved=len(resolved),
            correct=sum(p["correct"] for p in resolved),
            correct_pct=100 * sum(p["correct"] for p in resolved) / len(resolved) if resolved else None,
            dram_reads_increased=sum(p["dram_reads_increased"] is True for p in group),
            counters_available=sum(p["dram_reads_increased"] is not None for p in group),
        )

    def latency_gate(score, required):
        return score["n"] == required and score["p50"] <= 15 and score["p90"] <= 30

    overall = summary(warm)
    by_route = {route: summary([row for row in warm if row["route"] == route]) for route in ROUTES}
    direction_score = direction(pairs)
    residency = [
        dict(route=route, shape=shape, expected_ctas=shape[0],
             observed_ctas=sample["launch__grid_size"],
             observed_waves_per_sm=sample["launch__waves_per_multiprocessor"])
        for route in ROUTES for shape in RESIDENCY[route]
        if (sample := measured_counters.get((shape, "wave")))
    ]
    persist(out, dict(
        profile_sha256=frozen["profile_sha256"],
        prediction_sha256=prediction_sha, measurement_sha256=sha(actual),
        hot_graph=overall,
        **(dict(hot_graph_legacy=summary([dict(row, predicted_us=row["legacy_us"]) for row in warm]))
           if warm and "legacy_us" in warm[0] else {}),
        by_route=by_route,
        direction=direction_score,
        direction_by_route={route: direction([p for p in pairs if p["route"] == route])
                            for route in ROUTES},
        direction_by_intervention={kind: direction([p for p in pairs if p["kind"] == kind])
                                   for kind in ("cache", "residency")},
        direction_with_confirmed_dram_change=direction([
            pair for pair in pairs if pair["dram_reads_increased"] is True
        ]),
        residency_counters=residency,
        gates=dict(
            overall_latency=latency_gate(overall, sum(map(len, HOLDOUT.values()))),
            route_latency={route: latency_gate(by_route[route], len(HOLDOUT[route])) for route in ROUTES},
            directions=(direction_score["correct_pct"] or 0) >= 85,
            complete_counter_coverage=bool(measured_counters),
        ),
        pairs=pairs, skipped=skipped, rows=rows,
    ))


def main():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="action", required=True)
    for action in ("inventory", "probes", "freeze", "holdout", "counters", "score"):
        parser = commands.add_parser(action)
        parser.add_argument("--out", type=Path, required=True)
        if action in ("inventory", "probes", "holdout", "counters"):
            parser.add_argument("--build", type=Path, required=True)
        if action in ("holdout", "counters", "score"):
            parser.add_argument("--predictions", type=Path, required=True)
        if action == "freeze":
            parser.add_argument("--profile", type=Path, required=True)
            parser.add_argument("--suite", choices=("initial", "readiness"), default="initial")
        if action == "score":
            parser.add_argument("--actual", type=Path, required=True)
            parser.add_argument("--counters", type=Path)
    args = root.parse_args()
    if args.action == "inventory":
        collect_inventory(args.build, args.out)
    elif args.action == "probes":
        collect_probes(args.build, args.out)
    elif args.action == "freeze":
        freeze(args.profile, args.out, args.suite)
    elif args.action == "holdout":
        collect_holdout(args.build, args.predictions, args.out)
    elif args.action == "counters":
        collect_counters(args.build, args.predictions, args.out)
    else:
        score(args.predictions, args.actual, args.out, args.counters)


if __name__ == "__main__":
    main()
