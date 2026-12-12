"""Replay independent B200 confirmations without CUDA or refitting profiles."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim import Options, predict
from attention_sim.hardware.resource import dense_profile, phase
from attention_sim.paths.dense.fixed import sustained
from attention_sim.paths.dsa.execute import execute_sparse, load_sparse_profile
from attention_sim.paths.mla import expanded_fp8
from attention_sim.problem import from_shape
from harness.calibration.dense_steady import build
from harness.native import sha
from harness.validation import m7_state
from harness.validation import worker_mla_expanded as expanded
from harness.validation import worker_mla_fp8 as absorbed
from harness.validation import worker_paged_fp8 as paged
from harness.validation.audit_replay import RAW, REPORTS, load, m7, snapshot
from harness.validation.dsa_resource import control_ids, direction
from harness.validation.evidence import matches_source
from harness.validation.worker_paged_decode import compare, direction_summary

ROOT = RAW / "closure"
OUTPUT = REPORTS / "closure.json"
OPTIONS = Options(model="resource")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def metrics(pairs, *, primitive=False):
    pairs = list(pairs)
    errors = [100 * abs(pred / actual - 1) for pred, actual in pairs]
    p50, p90 = map(float, np.percentile(errors, [50, 90]))
    return dict(
        n=len(errors),
        p50=p50,
        p90=p90,
        max=max(errors),
        passed=bool(p50 <= 10 and p90 <= 20 if primitive else p50 < 15 and p90 < 30),
    )


def documents(lock, raw):
    f, a = (m7.read(ROOT / (name + ".json")) for name in (lock, raw))
    require(a.get("forecast_id", a.get("frozen_id")) == f["id"], "forecast mismatch")
    return f, a


def probes():
    hw = dense_profile()
    require(build() == hw["steady"], "detached calibration drift")
    samples = defaultdict(list)
    for file in ("bulk_holdout", "neighborhood"):
        with (ROOT / (file + ".csv")).open() as stream:
            for row in csv.DictReader(stream):
                samples[
                    int(row["packet_bytes"]), int(row["blocks"]), "hbm" if int(row["streaming"]) else "l2"
                ].append(float(row["bytes_per_us"]))
    groups = defaultdict(list)
    for (packet, ctas, tier), rates in samples.items():
        groups["sustained_" + tier].append((1 / sustained(hw, tier, packet, ctas), 1 / median(rates)))
    data = load(ROOT / "phases.json")
    for route in ("prefill", "decode"):
        for probe in ("pipe", "stats"):
            for row in data[route + "_resource_" + probe]["rows"]:
                for key, (elapsed, n) in row["phase_ns"].items():
                    if key not in hw["routes"][route]["phases_us"] or (
                        key in ("online_to_p", "score_read", "final_stats")
                    ) != (probe == "stats"):
                        continue
                    groups[key].append((phase(hw, route, key, row["shape"][2]), elapsed / (1000 * n)))

    def slope(probe):
        rows = {
            (r["shape"][4] + 1) // 64: r["us"] for r in data["decode_" + probe]["rows"] if r["shape"][2] == 4
        }
        return (rows[384] - rows[64]) / 320

    groups["long_online_exposed"].append(
        (hw["steady"]["online_exposed_us"], slope("stats") - slope("common"))
    )
    return {k: metrics(v, primitive=True) for k, v in groups.items()}


def dense():
    f, a = (load(ROOT / (name + ".json")) for name in ("dense", "native"))
    require(
        sha(ROOT / "dense.json") == a["prediction_sha256"] and f["binaries"] == a["binaries"],
        "forecast or executable mismatch",
    )

    def index(rows):
        out = {(tuple(r["shape"]), r["cache"]): r for r in rows}
        require(len(rows) == len(out), "duplicate shape/cache")
        return out

    obs, forecasts = index(a["rows"]), index(f["rows"])
    require(obs.keys() == forecasts.keys(), "missing dense measurements")
    groups = defaultdict(list)
    fast = []
    extrapolated = 0
    for (s, mode), r in forecasts.items():
        native = obs[s, mode]
        intent = dict(from_shape(s), cache="cold" if mode == "evicted" else "warm")
        v = predict(intent, options=OPTIONS)
        approx = predict(intent, options=Options(model="resource", solver="approx_fast"))
        require(
            native["verified"]
            and native["route"] == r["route"]
            and v["steady_profile_id"] == f["steady"]
            and v["latency_us"] == r["predicted_us"],
            "dense drift or unverified output",
        )
        require(
            v["traffic"] == approx["traffic"] == r.get("traffic", v["traffic"])
            and approx["latency_us"] == r.get("fast", v["latency_us"]),
            "fast validation failed",
        )
        groups[r["route"] + "_" + mode].append((v["latency_us"], native["us"]))
        fast.append((approx["latency_us"], v["latency_us"]))
        extrapolated += approx["solver"]["extrapolated_steps"]
    controls = defaultdict(list)

    def pair(kind, i, j):
        x, y = obs[i], obs[j]
        lo, hi = np.percentile(x["samples_us"], [10, 90])
        a, b = np.percentile(y["samples_us"], [10, 90])
        if hi < a or b < lo:
            controls[x["route"] + "_" + kind].append(
                (x["us"] - y["us"]) * (forecasts[i]["predicted_us"] - forecasts[j]["predicted_us"]) > 0
            )

    for s, mode in forecasts:
        if mode == "warmed":
            pair("cache", (s, mode), (s, "evicted"))
        if mode == "wave" and s[0] < 148 + 1:
            pair("wave", (s, mode), ((s[0] + 1, *s[1:]), mode))
    original = defaultdict(list)
    for r in load(snapshot("dense"))["rows"]:
        if r["cache"] == "warm":
            v = predict(dict(from_shape(r["shape"]), cache="warm"), options=OPTIONS)
            original[r["route"]].append((v["latency_us"], r["actual_us"]))
    return dict(
        prior_holdout={k: metrics(v) for k, v in original.items()},
        new={k: metrics(v) for k, v in groups.items()},
        controls={
            k: dict(correct=sum(v), decisive=len(v), passed=sum(v) / len(v) >= 0.85)
            for k, v in controls.items()
        },
        approx_vs_reference=metrics(fast),
        extrapolated_steps=extrapolated,
    )


def pagination():
    sources = [documents("paged", k) for k in paged.VARIANTS]
    f = sources[0][0]
    rows = paged.observed_rows(f, [a for _, a in sources])
    fp8 = [r for r in rows.values() if r["case"]["cache"] == "fp8"]
    old = metrics((r["predicted_us"], median(r["core_us"])) for r in fp8)
    for r in fp8:
        c = r["case"]
        v = predict(paged.case_spec("fp8", c["b"], c["p"] + 1), options=OPTIONS)
        require(v["latency_us"] == f["predictions"][c["id"]]["unit_us"], "shared memory prediction drift")
        r["predicted_us"] = v["latency_us"]
    return dict(
        previous=old,
        shared=metrics((r["predicted_us"], median(r["core_us"])) for r in fp8),
        directions={
            k: direction_summary([p for p in paged.native_pairs(rows) if p["kind"] == k], "resource")
            for k in ("shape", "bf16_to_fp8")
        },
    )


def mla():
    result = {}
    for route in ("prefill", "chunk"):
        f, a = documents(route + "-lock", route + "-raw")
        require(matches_source(f, sha(expanded_fp8.__file__)), "expanded recipe changed")
        points = defaultdict(list)
        launches = set()
        for case, row in zip(f["rows"], a["rows"], strict=True):
            require(case == row["case"] and len(row["samples"]) == 3, "MLA measurement mismatch")
            caches = [v for rank in row["layer_cache_specs"] for v in rank.values()]
            require(
                len(caches) == 1
                and caches[0]["dtype"] == "torch.uint8"
                and caches[0]["bytes_per_page"] == 32 * 576,
                "expected packed FP8",
            )
            b, q, p = (case[k] for k in ("b", "q", "p"))
            v = predict(dict(expanded.spec(b, q, p), kv_dtype="fp8_e4m3"), options=OPTIONS)
            require(
                v["boundary_us"] == f["predictions"][case["id"]]
                and v["profile_id"] == f["profile_id"]
                and v["hardware_profile_id"] == f["hardware_id"],
                "MLA profile drift",
            )
            for sample in row["samples"]:
                g = sample["geometry"]
                require(
                    (g["past"], g["query"], g["page_size"], g["backend"], g["chunks"])
                    == ([p] * b, [q] * b, 32, "FLASH_ATTN", v["history_chunks"]),
                    "wrong prefill execution",
                )
                expanded.mla.parse(expanded.spec(b, q, p, pages=g["rows"]))
                list(expanded.match(v["stages"], sample["stages"]))
                launches.add(sample["graph_launches"])
            for k, time in v["boundary_us"].items():
                points[k].append((time, median(x["times_us"][k] for x in row["samples"])))
        result[route] = dict(graph_launches=sorted(launches), **{k: metrics(v) for k, v in points.items()})
    f = m7.read(REPORTS / "worker_mla_fp8/frozen.json")
    c = m7.read(ROOT / "mla_controls.json")
    require(c["forecast_id"] == f["id"], "absorbed forecast mismatch")
    _, pairs = absorbed.warmed_controls(f, c)
    result["absorbed_cache"] = direction_summary([p for p in pairs if p["kind"] == "cache"], "resource")
    from copy import deepcopy

    shared = deepcopy(f)
    profile = dict(f["profiles"]["fp8"], merge=f["profiles"]["bf16"]["merge"])
    hw = dense_profile()
    for row in shared["controls"]:
        for state in row["forecasts"]:
            query = absorbed.spec("fp8", row["batch"], row["length"], state=state)
            row["forecasts"][state] = absorbed.fp8.predict(query, hw, profile)
    _, pairs = absorbed.warmed_controls(shared, c)
    result["shared_merge_cache"] = direction_summary(pairs, "resource")
    return result


def sparse():
    f, a = documents("sparse", "sparse_raw")
    extra, measured = documents("triplets", "triplets_raw")
    require(
        f["profile_id"] == extra["profile_id"] and not f["controls"].keys() & extra["controls"].keys(),
        "duplicate triplets",
    )
    f["controls"].update(extra["controls"])
    a["samples_us"].update(measured["samples_us"])
    hw = dense_profile()
    p = load_sparse_profile(hw)
    require(p["id"] == f["profile_id"], "sparse profile drift")
    for c in f["controls"].values():
        value = execute_sparse(control_ids(c), dict(hw, warp_locality=True), p)["attention_us"]
        require(value == c["warp"], "sparse execution drift")
    prior = load(ROOT / "warp_replay.json")
    before = m7.read(REPORTS / "dsa/stages/frozen.json")
    obs = m7.read(RAW / "dsa/stages/native.json")
    native = metrics(
        (v["total_us"], median(o["samples_us"])) for v, o in zip(prior["native"], obs["rows"], strict=True)
    )

    def check(samples, forecasts, pairs):
        groups = defaultdict(list)
        for kind, i, j in pairs:
            r = direction(samples[i], samples[j], dict(warp=forecasts[j] - forecasts[i]))
            groups[kind].append(r)
        return {
            k: dict(
                pairs=len(v),
                decisive=sum(bool(r["measured_direction"]) for r in v),
                correct=sum(
                    r["predicted_direction"]["warp"] == r["measured_direction"]
                    for r in v
                    if r["measured_direction"]
                ),
            )
            for k, v in groups.items()
        }

    old = m7.read(RAW / "dsa/stages/controlled.json")["samples_us"]
    # Cache pairs have their own paired samples, independent of the order study.
    grouped = check(old, prior["controls"], [x for x in before["pairs"] if x[0].startswith("order")])
    pairs = [
        ("order_" + k, name, name.removesuffix("ordered") + k)
        for name in f["controls"]
        if name.endswith("ordered")
        for k in ("grouped", "shuffled")
    ]
    new = check(a["samples_us"], {k: c["warp"] for k, c in f["controls"].items()}, pairs)
    return dict(
        prior_native=native,
        prior_order=grouped,
        new_order=new,
        new=metrics((c["warp"], median(a["samples_us"][k])) for k, c in f["controls"].items()),
    )


def v41():
    from harness.validation.v41_worker_module import sources

    f, a = documents("v41", "v41_raw")
    require(matches_source(f, sources()), "V4.1 sources changed")
    points = {}
    controls = defaultdict(list)
    for pred, actual in zip(f["rows"], a["rows"], strict=True):
        require(pred["past"] == actual["past"] and pred["roles"] == actual["roles"], "V4.1 batch changed")
        for role, time in pred["forecasts"].items():
            r = actual["native"][role]
            require(time["graph_batch"] == r["graph_batch"], "padding changed")
            points[role, len(pred["past"]), pred["past"][0]] = (
                r["samples_us"],
                time["latency_us"],
                r["graph_batch"],
            )
    for (role, b, n), (a, t, padding) in points.items():
        for kind, j in (("parity", (role, b, n + 1)), ("batch", (role, b + 1, n))):
            if j not in points:
                continue
            after, u, other = points[j]
            if kind == "batch" and n % 2:
                continue
            if kind == "batch" and other == padding:
                kind = "same_padding"
            controls[kind].append(compare(a, after, {"resource": t}, {"resource": u}))
    return dict(
        latency=metrics((t, median(samples)) for samples, t, _ in points.values()),
        directions={k: dict(pairs=len(v), **direction_summary(v, "resource")) for k, v in controls.items()},
    )


def migration():
    from harness.validation import (
        dsa_indexer_resource,
        dsa_prefill_core,
        dsa_prefill_indexer_resource,
        worker_mla,
    )

    cases = dict(
        dense=from_shape([5, 32, 8, 1, 6446]),
        paged=paged.case_spec("bf16", 4, 4097),
        fp8=paged.case_spec("fp8", 4, 4097),
        absorbed=worker_mla.spec(4, 2048),
        expanded=expanded.spec(2, 383, 2272, boundary="core"),
        expanded_fp8=dict(expanded.spec(2, 383, 2272, boundary="core"), kv_dtype="fp8_e4m3"),
        sparse=dsa_prefill_core.problem(1, 128),
        scan=dsa_indexer_resource.spec(4, 8192),
        prefill_scan=dsa_prefill_indexer_resource.spec(1, 4096),
        hca=dict(
            family="deepseek_v4",
            boundary="core",
            variant="hca",
            requests=[dict(id="r", query_tokens=1, past_tokens=4000)],
        ),
        c2=dict(
            family="deepseek_v41",
            boundary="core",
            compress_ratio=2,
            requests=[dict(id="r", past_tokens=4095)],
        ),
    )
    out = {}
    for label, spec in cases.items():
        out[label] = {}
        for target in ("b300", "dv100p", "dv105"):
            v = predict(dict(spec, target_spec=target), options=OPTIONS)
            require(v["status"] == "scenario", (label, target, v.get("reason")))
            out[label]["b200"] = v["source_latency_us"]
            out[label][target] = v["policies_us"]
    return out


def gates():
    import gzip

    by_phase = {}
    for group, report in load(snapshot("rm21"))["worker"].items():
        if group == "kda_decode":
            by_phase[group] = {"scope": "fused_in_recurrent_core"}
            continue
        name = "rsqrt_silu" if group.startswith("gdn") else "layer_norm_gated_fwd_kernel"
        with gzip.open(RAW / f"rm21/confirm_{group}.json.gz", "rt") as stream:
            archive = json.load(stream)
        pairs = []
        for v, r in zip(report["rows"], archive["rows"], strict=True):
            require(all(v[k] == r[k] for k in ("b", "p", "q")), "gate shape drift")
            times = [
                sum(e["us"] for step in sample for e in step["events"] if name in e["name"])
                for sample in r["control"] or r["samples"]
            ]
            if "output_gate" in v["stages"]:
                require(min(times) > 0, "gate trace missing")
                pairs.append((v["stages"]["output_gate"], median(times)))
        by_phase[group] = dict(
            **metrics(pairs, primitive=True), median_absolute_us=median(abs(t - u) for t, u in pairs)
        )
    return by_phase


def timer_controls():
    f, a = (load(ROOT / (name + ".json")) for name in ("inside", "inside_raw"))
    require(
        sha(ROOT / "inside.json") == a["prediction_sha256"] and f["binaries"] == a["binaries"],
        "graph timer source mismatch",
    )
    rows = {(tuple(c["shape"]), c["cache"]): c for c in a["rows"]}
    original = [r for r in load(ROOT / "dense.json")["rows"] if r["cache"] in ("warmed", "evicted")]
    require(
        original == f["rows"] and len(rows) == len(original) == len(a["rows"]), "paired timer panel drift"
    )
    cases = defaultdict(list)
    directions = defaultdict(list)
    hw = dense_profile()
    for c in original:
        s, mode, route = tuple(c["shape"]), c["cache"], c["route"]
        r = rows[s, mode]
        require(
            r["verified"] and r["smem_bytes"] == hw["routes"][route]["compiled_shared_bytes"],
            "invalid kernel",
        )
        cases[route + "_" + mode].append((c["predicted_us"], r["us"]))
        if mode == "warmed":
            cold = rows[s, "evicted"]
            delta = (
                next(
                    x["predicted_us"]
                    for x in original
                    if x["shape"] == c["shape"] and x["cache"] == "evicted"
                )
                - c["predicted_us"]
            )
            left, right = np.percentile(r["samples_us"], [10, 90])
            low, high = np.percentile(cold["samples_us"], [10, 90])
            if high < left or right < low:
                directions[route].append((cold["us"] - r["us"]) * delta > 0)
    return dict(
        latency={k: metrics(v) for k, v in cases.items()},
        direction={
            k: dict(correct=sum(v), decisive=len(v), passed=sum(v) / len(v) >= 0.85)
            for k, v in directions.items()
        },
    )


def warp_mix():
    samples = defaultdict(list)
    with (ROOT / "mix.csv").open() as stream:
        for row in csv.DictReader(stream):
            samples[int(row["mask"]), int(row["ctas"]), int(row["steps"])].append(float(row["us"]))

    # Subtract the short run to eliminate common dispatch and prologue.
    def slope(mask, n):
        short, long = (samples[mask, n, k] for k in (512, 2048))
        require(len(short) == len(long) == 7, "missing warp role timings")
        return (median(long) - median(short)) / 1536

    result = {}
    for mask, role in [(3, "mma_exp2"), (5, "mma_copy"), (6, "exp2_copy"), (7, "mma_exp2_copy")]:
        points = []
        for n in (4, 32, 64, 96, 148):
            predicted = max(slope(bit, n) for bit in (1, 2, 4) if mask & bit)
            points.append((predicted, slope(mask, n)))
        result[role] = metrics(points, primitive=True)
    scalar = defaultdict(list)
    with (ROOT / "scalar.csv").open() as stream:
        for row in csv.DictReader(stream):
            scalar[row["probe"], int(row["width"]), int(row["repeats"]), int(row["blocks"])].append(
                float(row["us"])
            )
    from attention_sim.microarch.service_curve import curve

    for name in ("exp2", "alu", "reduce", "cast", "online", "load", "append", "gather"):
        points = []
        for w, r in sorted({(w, r) for k, w, r, _ in scalar if k == name}):
            grid = {n: median(scalar[name, w, r, n]) for n in (1, 8, 32, 148)}
            points.extend((curve(grid, n), median(scalar[name, w, r, n])) for n in (4, 16, 64))
        result[name] = metrics(points, primitive=True)
    return result


def build_report():
    doc = dict(
        raw_sha256={p.name: sha(p) for p in sorted(ROOT.iterdir()) if p.is_file()},
        primitives=probes(),
        warp_mix=warp_mix(),
        dense=dense(),
        timer_controls=timer_controls(),
        gates=gates(),
        paged_fp8=pagination(),
        mla_fp8=mla(),
        sparse=sparse(),
        hca=m7_state.publication(m7.read(ROOT / "hca.json")),
        v41=v41(),
        scenarios_us=migration(),
        indexers={
            k: {s: m["resource"]["ape_pct"] for s, m in metrics.items()}
            for k, metrics in [
                ("decode", load(snapshot("dsa_indexer"))["metrics"]["all"]),
                ("prefill", load(snapshot("dsa_prefill_indexer"))["metrics"]),
            ]
        },
        projections={k: v["projection_busy"] for k, v in load(snapshot("rm21"))["worker"].items()},
    )
    return doc


def replay_physical_rows(fixtures):
    """Optional full replay using the large original top-k index matrices."""
    from harness.validation.dsa_resource_transfer import load_case, stages

    before = m7.read(REPORTS / "dsa/stages/frozen.json")
    expected = load(ROOT / "warp_replay.json")
    hw = dict(dense_profile(), warp_locality=True)
    p = load_sparse_profile(hw)
    require(p["id"] == expected["profile_id"], "physical fixture profile mismatch")
    for key, c in before["controls"].items():
        v = execute_sparse(control_ids(c), hw, p, warm=not c["cold"])
        require(v["attention_us"] == expected["controls"][key], "sparse intervention drift")
    for case, row in zip(before["native"], expected["native"], strict=True):
        require(stages(load_case(case, fixtures), hw, p, "prepared_core") == row, "sparse physical row drift")


def benchmark_solver():
    """Host CPU timing is intentionally separate from deterministic evidence."""
    from time import process_time_ns

    points = {}
    for s in ((1, 32, 1, 1, 25086), (5, 32, 8, 1, 25086), (2, 32, 8, 1073, 0)):
        spec = from_shape(s)
        group = points[str(s)] = {}
        for solver in ("reference", "exact_fast", "approx_fast"):
            options = Options(model="resource", solver=solver)
            predict(spec, options=options)
            samples = []
            for _ in range(7):
                start = process_time_ns()
                result = predict(spec, options=options)
                samples.append((process_time_ns() - start) / 1e6)
            group[solver] = dict(cpu_ms=median(samples), latency_us=result["latency_us"])
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dsa-fixtures", type=Path)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        print(json.dumps(benchmark_solver(), indent=2))
        return
    if args.dsa_fixtures:
        replay_physical_rows(args.dsa_fixtures)
    encoded = json.dumps(build_report(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.check:
        require(OUTPUT.read_text() == encoded, "closure report drift")
    else:
        OUTPUT.write_text(encoded)
    print(OUTPUT)


if __name__ == "__main__":
    main()
