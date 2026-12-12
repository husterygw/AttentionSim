"""Freeze and verify CSA decode indexer and native indexer/core composition."""

import argparse
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa import decode_indexer as dsa_indexer
from attention_sim.paths.deepseek_v4 import csa as v4_csa, csa_indexer as model, decode as v4_decode
from attention_sim.hardware.resource import load_resource
from harness.calibration.v4_csa_indexer_resource import check_launch, check_worker
from harness.native import persist, sha
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles, require_b200
from harness.validation.mla_eval import verified
from harness.validation.v4_decode import ROOT, spec as base_spec
from harness.validation.worker_paged_decode import compare, direction_summary

CATALOG = ROOT / "configs/suites/v4/csa_resource_catalog.json"
PANEL = {
    "cooperative": ((1, 1), (1, 4), (1, 2045), (1, 32768), (2, 16384), (4, 256), (4, 4096), (8, 8192),
                    (16, 1536), (32, 2048), (33, 17041), (34, 4105), (63, 16639), (64, 6144),
                    (0, (0, 3, 254, 2047, 65536)), (0, (384, 701, 809, 1830, 2044, 4623, 9259, 16387))),
    "persistent": ((65, 2), (65, 2046), (66, 2047), (72, 98302), (72, 98303), (80, 131309), (96, 2049),
                   (128, 1536), (128, 4096), (128, 6144), (128, 26499), (128, 98306), (112, 123071),
                   (128, 262143), (0, (129, 511, 1023, 32779, 17355) * 13),
                   (0, (63, 16375, 12351, 27411, 163993, 137, 513, 2047) * 12)),
}
COMBINE = {"cooperative": {0, 2, 5, 8}, "persistent": {0, 1, 7, 8}}
CACHE = ((1, 399), (1, 12003), (4, 6203), (8, 22371), (16, 16791), (32, 8219), (64, 11713), (65, 7703), (96, 7249))
LENGTH = ((1, 251, 2507), (4, 2039, 5717), (8, 3127, 12079), (16, 3271, 65511),
          (32, 1047, 8347), (64, 3559, 35591), (72, 2333, 27439), (96, 4711, 106699))


def panel(probes, worker, catalog):
    prior = json.loads((ROOT / "reports/b200/v4/indexer_frozen.json").read_text())
    used = {(r["past"],) * r["b"] for r in prior["cases"] if r["q"] == 1}
    used.update(tuple(r["past"]) for r in probes["rows"])
    used.update((r["past"],) * r["batch"] for r in worker["rows"])
    controls = {(p,) * b for b, p in CACHE} | {(p,) * b for b, a, z in LENGTH for p in (a, z)}
    if controls & used or len(controls) != len(CACHE) + 2 * len(LENGTH):
        raise ValueError("CSA controls overlap calibration or older measurements")
    used.update(controls)
    rows = []
    for group, cases in PANEL.items():
        for i, (b, p) in enumerate(cases):
            if b:
                n = next(p + d for d in (0, -1, 1, -3, 3, -7, 7, -17, 17)
                         if (p + d,) * b not in used and 0 <= p + d < model.VISIBLE_LIMIT)
                past = (n,) * b
            else:
                past = p
            if past in used or ((len(past) <= 64) != (group == "cooperative")):
                raise ValueError("invalid or reused CSA holdout shape")
            used.add(past)
            source = min(catalog["rows"], key=lambda r: (abs(r["batch"] - len(past)), abs(r["past"] - max(past)), r["row"]))
            rows.append(dict(id=f"{group}-{i:02}", cohort="holdout", group=group, past=past,
                             cache="hot", anchor=source, compose=i in COMBINE[group]))
    for i, (b, p) in enumerate(CACHE):
        for state in ("hot", "cold"):
            rows.append(dict(id=f"cache-{i:02}-{state}", cohort="cache", past=(p,) * b, cache=state))
    for i, (b, a, z) in enumerate(LENGTH):
        for state, p in (("short", a), ("long", z)):
            rows.append(dict(id=f"length-{i:02}-{state}", cohort="length", past=(p,) * b, cache="hot"))
    return rows


def sources():
    return {Path(p).name: sha(p) for p in (__file__, model.__file__, dsa_indexer.__file__,
                                         v4_csa.__file__, v4_decode.__file__)}


def freeze(candidate, probes, worker):
    hw = load_resource()
    shared = dsa_indexer.load_indexer_profile(hw)
    p = model.load_profile(hw, shared, candidate)
    data, pilot, source = map(verified, (probes, worker, CATALOG))
    if (data["id"], pilot["id"]) != (p["provenance"]["probe_id"], p["provenance"]["worker_id"]):
        raise ValueError("CSA inputs differ from the calibration sources")
    decode = v4_decode.load_decode_profile(hw)
    core_profile = v4_csa.load_csa_profile(hw, decode)
    rows = panel(data, pilot, source)
    for r in rows:
        problem = base_spec("csa", r["past"])
        case = model.shape(dict(problem, boundary="indexer", cache=r["cache"]))
        f = model.estimate(case, hw, shared, p)
        r.update(resource=dict(total=f["latency_us"], **f["service_us"]), launch=f["launch"],
                 kernel=f["geometry"]["topk_kernel"], selected=f["geometry"]["selected"])
        if r.get("compose"):
            core = v4_csa.predict(problem, hw, decode, core_profile)
            r["composed_us"] = f["latency_us"] + core["latency_us"]
    body = dict(profile=p, sources=sources(), core_id=core_profile["id"], core_layout=core_profile["layout"],
                catalog_id=source["id"], rows=rows)
    return dict(body, id=digest(body))


def combination(indexer, past, layout, seed):
    from benchmarks.vllm.v4_csa import Prepared
    from harness.collect.graph_time import sample
    from harness.collect.mla_worker_decode import kernel_timings
    from harness.validation.v4_decode_resource import verify_window

    local = [tuple(i for i in row if i >= 0) for row in indexer.out.tolist()]
    strides = layout["window_page_stride"], layout["compressed_page_stride"]
    core = Prepared(past, local, strides, seed, full_pool=True)
    verify_window(core, past)
    core.use_indexer_output(indexer.out)
    error = core.verify()

    def run():
        indexer.run()
        core.run()

    times = sample(run)
    stages = kernel_timings(run, launch_details=True, timeline=True)
    if len(stages) != 5 or "head64::flash_fwd_splitkv" not in stages[-1]["kernel"]:
        raise ValueError("unexpected native CSA combination launches")
    return dict(samples_us=times, max_abs=error, launch=[dict(kernel=s["kernel"].split("<", 1)[0],
                       launch=s["launch"], samples_us=s["samples_us"], starts_us=s["starts_us"]) for s in stages])


def collect(lock):
    from benchmarks.vllm.v4_csa_indexer import Case, environment
    from harness.collect.graph_time import sample
    from microbench.v4_csa_indexer_resource import elapsed, eviction, taps

    f = verified(lock)
    if f["sources"] != sources():
        raise ValueError("CSA sources changed after the forecast")
    meta = require_b200()
    rows, previous, case = [], None, None
    with environment() as cfg:
        evict = eviction()
        for i, r in enumerate(f["rows"]):
            past = r["past"]
            if previous != past:
                case = Case(cfg, past, f["profile"]["index_layout"]["strides"][0], 89113 + i)
                with case.context():
                    numeric = case.verify()
            previous = past
            with case.context():
                graph = sample(case.run) if r["cohort"] == "holdout" else None
                stages = taps(case.run, evict.sum if r["cache"] == "cold" else None)
                check_launch(past, stages)
                composed = combination(case, past, f["core_layout"], 32719 + i) if r.get("compose") else None
            rows.append(dict(id=r["id"], graph_us=graph, activity_us=elapsed(stages), stages=stages,
                             numeric=numeric, composed=composed))
            print(r["id"], round(median(graph or elapsed(stages)), 3), flush=True)
    body = dict(meta, frozen_id=f["id"], rows=rows, protocol="native_csa_indexer_cuda_graph")
    return dict(body, id=digest(body))


def score(lock, observed):
    frozen, data = map(verified, (lock, observed))
    if frozen["id"] != data["frozen_id"] or not matches_source(frozen, sources()):
        raise ValueError("CSA observations are not associated with this frozen model")
    main, controls, combined = [], {}, []
    for f, r in zip(frozen["rows"], data["rows"], strict=True):
        check_launch(f["past"], r["stages"])
        grids = {k: s["launch"]["grid"] for k, s in r["stages"].items()}
        if (r["id"] != f["id"] or r["numeric"]["counts"] != f["selected"] or grids != f["launch"]
                or not 0 <= r["numeric"]["score_max_abs"] <= .0003):
            raise ValueError(f"CSA numeric or launch mismatch at {f['id']}")
        actual = dict(total=r["graph_us"] or r["activity_us"], **{k: s["samples_us"] for k, s in r["stages"].items()})
        entry = dict(f, actual=actual, numeric=r["numeric"])
        if f["cohort"] == "holdout":
            main.append(entry)
        else:
            controls[f["id"]] = entry
        if f.get("compose"):
            comp = r["composed"]
            stages = comp["launch"]
            b = len(f["past"])
            expected = list(f["launch"].values()) + [[b, 1, 1], [1, b, 1]]
            if ([x["launch"]["grid"] for x in stages] != expected or comp["max_abs"] > .007
                    or stages[-2]["kernel"] != "Kernel"):
                raise ValueError(f"CSA combination verification failed at {f['id']}")
            combined.append(dict(id=f["id"], predicted=f["composed_us"], samples=comp["samples_us"], max_abs=comp["max_abs"]))
    metrics = {}
    for group in PANEL:
        rows = [r for r in main if r["group"] == group]
        metrics[group] = dict(count=len(rows), **{
            stage: percentiles(ape([r["resource"][stage] for r in rows], [r["actual"][stage] for r in rows]))
            for stage in ("total", "clear", "scan", "topk")})
    outcome, pairs = {}, {}
    for k, shapes, states in (("cache", CACHE, ("hot", "cold")), ("length", LENGTH, ("short", "long"))):
        pairs[k] = []
        for i in range(len(shapes)):
            a, b = (controls[f"{k}-{i:02}-{label}"] for label in states)
            result = compare(a["actual"]["total"], b["actual"]["total"],
                             {"resource": a["resource"]["total"]}, {"resource": b["resource"]["total"]})
            pairs[k].append(dict(before=a["id"], after=b["id"], **result))
        outcome[k] = direction_summary(pairs[k], "resource")
    combined_stats = percentiles(ape([r["predicted"] for r in combined], [r["samples"] for r in combined]))
    passing = (all(m["count"] == 16 and m["total"]["p50"] < 15 and m["total"]["p90"] < 30 for m in metrics.values())
               and len(combined) == 8 and combined_stats["p50"] < 15 and combined_stats["p90"] < 30
               and all(g["passed"] for g in outcome.values()))
    body = dict(frozen_id=frozen["id"], measurement_id=data["id"], verified=passing, metrics=metrics,
                combined=combined_stats, composed_rows=combined, interventions=outcome, pairs=pairs, holdout=main,
                score_max_abs=max(r["numeric"]["score_max_abs"] for r in data["rows"]))
    return dict(body, id=digest(body))


def publish(lock, observed):
    f, s = map(verified, (lock, observed))
    if f["id"] != s["frozen_id"] or not s["verified"]:
        raise ValueError("CSA indexer and composition have not passed the CUDA Graph holdout")
    body = {k: v for k, v in f["profile"].items() if k != "id"}
    body.update(verified_kernels=sorted({r["kernel"] for r in s["holdout"]}), validation_id=s["id"])
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, names in (("freeze", ("candidate", "probes", "worker")), ("collect", ("lock",)),
                          ("score", ("lock", "native")), ("publish", ("lock", "results"))):
        command = sub.add_parser(action)
        for name in (*names, "out"):
            command.add_argument(name, type=Path)
    a = p.parse_args()
    actions = dict(freeze=lambda: freeze(a.candidate, a.probes, a.worker), collect=lambda: collect(a.lock),
                   score=lambda: score(a.lock, a.native), publish=lambda: publish(a.lock, a.results))
    persist(a.out, actions[a.action]())
