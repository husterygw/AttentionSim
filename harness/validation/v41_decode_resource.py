"""Freeze, replay and score independent B200 V4.1 MegaAttention panels."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import decode as model
from attention_sim.hardware.resource import load_resource
from harness.native import persist, sha
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles, require_b200
from harness.validation.mla_eval import verified
from harness.validation.v4_decode import ROOT
from harness.validation.worker_paged_decode import compare, direction_summary
from microbench.v41_decode_resource import CORE, MAP, check_core, check_map, cluster, span, spec

PANEL = ((1, 17), (1, 54), (1, 98), (1, 121), (1, 130), (2, 1), (2, 64), (2, 129),
         (3, 512), (3, 1024), (4, 63), (4, 1541), (5, 151), (7, 639), (8, 130), (8, 1810),
         (9, 1010), (12, 4079), (15, 417), (17, 2091), (20, 128), (23, 8189), (30, 1543), (32, 4107))
RAGGED = {12: (0, 29, 65, 120, 151), 17: (61, 126, 258, 990, 2050, 4079),
          18: (14, 64, 101, 126, 417), 21: (16, 60, 64, 424, 1021, 2045, 8053, 8189)}
RESIDENCY = ((1, 118), (2, 705), (3, 189), (5, 1515), (8, 188), (12, 4032), (24, 1037), (32, 3211))
LOCALITY = ((2, 2947), (5, 5487), (8, 7371), (17, 6839), (24, 4131), (30, 7013))
TILES = ((6, 64), (10, 128), (18, 256), (26, 448))
CATALOG = ROOT / "configs/suites/v4/resource_decode_catalog.json"


def sources():
    files = ("attention_sim/paths/deepseek_v41/decode.py", "benchmarks/vllm/v41_decode_resource.py",
             "microbench/v41_decode_worker.py", "microbench/v41_decode_resource.py",
             "harness/calibration/v41_decode_resource.py", "harness/validation/v41_decode_resource.py")
    return {f: sha(ROOT/f) for f in files}


def previous_shapes(probe, witness, counter, ratio):
    prior = json.loads((ROOT/"reports/b200/v4/v41_frozen.json").read_text())
    before = {tuple(int(q["past_tokens"]) for q in r["spec"]["requests"])
              for r in prior["cases"] if r["spec"]["compress_ratio"] == ratio}
    before.update(tuple(r["past"]) for r in witness["rows"])
    before.update((r["past"],)*r["batch"] for data in (probe, counter) for r in data["rows"] if r["ratio"] == ratio)
    return before


def freeze(candidate, probe, worker, counter):
    hw = load_resource()
    p = model.load_profile(hw, candidate)
    if (p["worker_id"], p["probe_id"], p["counter_id"]) != (worker["id"], probe["id"], counter["id"]):
        raise ValueError("worker, probe, or counter evidence changed")
    catalog = verified(CATALOG)
    cases = []
    for ratio in range(3):
        used = previous_shapes(probe, worker, counter, ratio)
        for i, (b, length) in enumerate(PANEL):
            pattern = RAGGED.get(i, (length,))
            past = tuple(pattern[j % len(pattern)] for j in range(b))
            if past in used:
                raise ValueError(f"reused primary case: {ratio}, {past}")
            used.add(past)
            anchor = min(catalog["rows"], key=lambda r: (abs(r["batch"]-b), abs(r["past"]-length), r["row"]))
            problem = spec(ratio, past, execution="vllm_worker" if b not in p["graph_batches"] else "prepared")
            cases.append(record(f"{ratio}-holdout-{i:02}", problem, p, hw, anchor=anchor, cohort="holdout"))
        for i, (b, pos) in enumerate(RESIDENCY):
            past = (pos,)*b
            if past in used:
                raise ValueError(f"reused residency test: {ratio}, {past}")
            used.add(past)
            for state in ("hot", "cold"):
                problem = spec(ratio, past, state)
                cases.append(record(f"{ratio}-residency-{i:02}-{state}", problem, p, hw, cohort="residency",
                                    intervention=f"residency-{i:02}", level=state))
        for i, (b, edge) in enumerate(TILES):
            # SWA crosses the 64-to-65 tile boundary at several occupancies.
            n = edge*ratio if ratio else model.TILE
            for mode, pos in (("before", n-1), ("after", n+(ratio-1 if ratio else 0))):
                past = (pos,)*b
                if past in used:
                    raise ValueError(f"reused tile control: {ratio}, {past}")
                used.add(past)
                problem = spec(ratio, past)
                cases.append(record(f"{ratio}-tiles-{i:02}-{mode}", problem, p, hw, cohort="tiles",
                                    intervention=f"tiles-{i:02}", level=mode))
        if ratio:
            for i, (b, pos) in enumerate(LOCALITY):
                past = (pos,)*b
                if past in used:
                    raise ValueError(f"reused locality control: {ratio}, {past}")
                used.add(past)
                for state in ("hot", "cold"):
                    for mode in ("clustered", "random"):
                        problem = spec(ratio, past, state)
                        cases.append(record(f"{ratio}-locality-{i:02}-{state}-{mode}", problem, p, hw, cohort="locality",
                                            intervention=f"locality-{i:02}-{state}", level=mode, placement=mode))
    body = dict(cases=cases, sources=sources(), profile=p, worker_id=worker["id"], catalog_id=catalog["id"])
    return dict(body, id=digest(body))


def record(name, problem, profile, hw, **labels):
    case = parse_case(problem, labels, profile)
    prediction = model.estimate(case, hw, profile)
    return dict(id=name, spec=problem, forecast=prediction, **labels)


def parse_case(problem, labels, profile):
    case = model.shape(problem, profile["graph_batches"])
    return cluster(case) if labels.get("placement") == "clustered" else case


def collect(f):
    import torch
    from benchmarks.vllm.v41_decode_resource import Case
    from harness.collect.graph_time import sample
    from microbench.v4_csa_indexer_resource import eviction
    from microbench.v41_decode_resource import launches, merge_launches

    if f["sources"] != sources():
        raise ValueError("model or fixture changed since freeze")
    meta = require_b200()
    evict = eviction().sum
    profile = f["profile"]
    rows = []
    with torch.inference_mode():
        previous = None
        fixture = None
        for i, r in enumerate(f["cases"]):
            case = parse_case(r["spec"], r, profile)
            key = (case.ratio, case.past, case.graph_batch)
            if r["cohort"] == "locality" and r["placement"] == "random":
                continue
            if key != previous:
                alternate = model.shape(r["spec"], profile["graph_batches"]) if r["cohort"] == "locality" else None
                fixture = Case(case, profile["layouts"][str(case.ratio)], 32107+i, alternate=alternate)
            elif r["cohort"] == "locality":
                alternate = model.shape(r["spec"], profile["graph_batches"])
            else:
                fixture.select(case)
            previous = key

            def measure(row, graph=None):
                numeric = fixture.verify()
                taps = launches(fixture, fixture.case.cache, evict)
                return dict(id=row["id"], activity_us=span(taps), graph_us=graph, stages=taps, numeric=numeric)

            if r["cohort"] == "locality":
                next_row = f["cases"][i+1]
                if next_row["intervention"] != r["intervention"] or next_row["placement"] != "random":
                    raise ValueError("expected a clustered/random replay pair")
                fixture.select(case)
                a = measure(r)
                fixture.select(alternate)
                b = measure(next_row)
                b["stages"] = merge_launches(b["stages"], launches(fixture, case.cache, evict))
                fixture.select(case)
                a["stages"] = merge_launches(a["stages"], launches(fixture, case.cache, evict))
                for row in (a, b):
                    row["activity_us"] = span(row["stages"])
                    rows.append(row)
            else:
                graph = sample(fixture.run) if r["cohort"] == "holdout" else None
                rows.append(measure(r, graph))
            last = rows[-1]
            print(last["id"], round(median(last["activity_us"]), 3), flush=True)
    body = dict(meta, protocol="native_prepared_mega_decode_cuda_graph", frozen_id=f["id"], rows=rows)
    return dict(body, id=digest(body))


def worker_timing(worker, hw, profile):
    # A diagnostic using only worker shapes. Exact per-layer NVFP4 indices and
    # cache residency are not observed by the worker launch audit.
    rows = []
    for s in worker["rows"]:
        events = [e for e in s["launches"] if CORE in e["kernel"]]
        earlier = [e for e in s["launches"] if MAP in e["kernel"]]
        for j, ratio in enumerate((0, 2, 1)):
            observed = events[j]["us"]
            if ratio:
                observed += events[j]["start_us"] - earlier[j-1]["start_us"]
            predictions = {}
            for cache in ("hot", "cold"):
                case = model.shape(spec(ratio, s["past"], cache, "vllm_worker"), profile["graph_batches"])
                predictions[cache] = model.estimate(case, hw, profile)["latency_us"]
            rows.append(dict(ratio=ratio, batch=len(s["past"]), past=s["past"][0], graph_batch=s["graph"]["tokens"],
                             trace_us=observed, estimated_us=predictions))
    return rows


def score(f, data, worker):
    if not matches_source(f, sources()) or data["frozen_id"] != f["id"] or f["worker_id"] != worker["id"]:
        raise ValueError("validation provenance differs from the frozen predictions")
    held, groups, controlled, details = {}, {}, {}, []
    for r, a in zip(f["cases"], data["rows"], strict=True):
        p, ratio = r["forecast"], r["spec"]["compress_ratio"]
        stages = a["stages"]
        check_core(ratio, p["geometry"]["graph_batch"], stages["fused"])
        if ratio:
            check_map(p["geometry"]["graph_batch"], stages["map"])
        if r["id"] != a["id"] or a["numeric"]["checked_rows"] != len({0, p["geometry"]["batch"]//2, p["geometry"]["batch"]-1}):
            raise ValueError("numerical or timing output differs from forecast")
        error, = ape([p["latency_us"]], [a["activity_us"]])
        details.append(dict(id=r["id"], cohort=r["cohort"], ratio=ratio, prediction=p["latency_us"],
                            actual=median(a["activity_us"]), ape=error, **a["numeric"]))
        if r["cohort"] == "holdout":
            graph_error, = ape([p["latency_us"]], [a["graph_us"]])
            details[-1].update(graph_us=median(a["graph_us"]), graph_ape=graph_error)
            held.setdefault(ratio, []).append(details[-1])
        else:
            controlled.setdefault((ratio, r["cohort"], r["intervention"]), {})[r["level"]] = (p, a)
    directions = []
    levels = {"residency": ("hot", "cold"), "tiles": ("before", "after"), "locality": ("clustered", "random")}
    for (ratio, cohort, name), pool in controlled.items():
        (pa, a), (pb, b) = (pool[k] for k in levels[cohort])
        result = compare(a["activity_us"], b["activity_us"], {"resource": pa["latency_us"]}, {"resource": pb["latency_us"]})
        directions.append(dict(ratio=ratio, cohort=cohort, id=name, **result))
    for ratio in range(3):
        rows = held[ratio]
        activity = percentiles([x["ape"] for x in rows])
        graph = percentiles([x["graph_ape"] for x in rows])
        d = [r for r in directions if r["ratio"] == ratio]
        direction = direction_summary(d, "resource")
        subsets = {kind: direction_summary([r for r in d if r["cohort"] == kind], "resource")
                   for kind in levels if any(r["cohort"] == kind for r in d)}
        passed = (len(rows) == 24 and activity["p50"] < 15 and activity["p90"] < 30
                  and graph["p50"] < 15 and graph["p90"] < 30 and direction["passed"])
        groups[str(ratio)] = dict(n=len(rows), activity=activity, graph=graph, direction=direction,
                                  interventions=subsets, passed=passed)
    body = dict(frozen_id=f["id"], data_id=data["id"], groups=groups, details=details, directions=directions,
                worker_diagnostic=worker_timing(worker, load_resource(), f["profile"]))
    return dict(body, id=digest(body))


def publish(f, report):
    if f["id"] != report["frozen_id"] or f["sources"] != sources():
        raise ValueError("cannot publish a different MegaAttention model")
    profile = {k: v for k, v in f["profile"].items() if k != "id"}
    profile["verified_ratios"] = [int(k) for k, v in report["groups"].items() if v["passed"]]
    if not profile["verified_ratios"]:
        raise ValueError("no route passed independent validation")
    return dict(profile, id=digest(profile))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fields in (("freeze", ("candidate", "probe", "worker", "counter", "out")),
                         ("collect", ("frozen", "out")), ("score", ("frozen", "data", "worker", "out")),
                         ("publish", ("frozen", "report", "out"))):
        p = commands.add_parser(name)
        for field in fields:
            p.add_argument(field, type=Path)
    a = parser.parse_args()
    if a.command == "freeze":
        result = freeze(a.candidate, verified(a.probe), verified(a.worker), verified(a.counter))
    elif a.command == "collect":
        result = collect(verified(a.frozen))
    elif a.command == "score":
        result = score(verified(a.frozen), verified(a.data), verified(a.worker))
    else:
        result = publish(verified(a.frozen), verified(a.report))
    persist(a.out, result)
