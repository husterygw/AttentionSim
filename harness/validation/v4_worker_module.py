"""Independently freeze and score the B200 native V4.0 worker attention module."""

import argparse
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4 import worker_module as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.v4_compressor_resource import INDEX, MAIN
from harness.native import persist, sha
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.v4_decode import ROOT
from harness.validation.worker_paged_decode import compare, direction_summary
from microbench.v4_worker_module import shape

CATALOGS = {"swa": "resource_decode_catalog.json", "csa": "csa_resource_catalog.json"}
PANEL = ((1, 6), (1, 7), (1, 35), (1, 383), (1, 2050), (1, 2051),
         (2, 190), (2, 191), (4, 3070), (4, 3071), (8, 47), (8, 4095),
         (16, 193), (16, 767), (24, 193), (32, 35), (32, 767), (33, 767),
         (40, 383), (63, 223), (64, 223), (65, 223), (96, 735), (128, 35))
RAGGED = {14: (2, 5, 11, 59, 178, 193), 22: (19, 34, 45, 117, 266, 399, 498, 735)}
WITNESSES = {0, 5, 8, 11, 14, 17, 20, 21, 23}
PAIRS = {"swa": ((2, 3), (6, 7), (10, 11), (13, 16), (16, 17), (20, 21),
                 (2, 15), (15, 23), (3, 13), (13, 20)),
         "csa": ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13),
                 (13, 16), (16, 17), (20, 21), (2, 15), (15, 23), (3, 13), (13, 20))}


def lock_sources():
    paths = ("attention_sim/paths/deepseek_v4/worker_module.py", "benchmarks/vllm/v4_worker_module.py",
             "harness/calibration/v4_worker_module.py", "microbench/v4_worker_module.py",
             "harness/validation/v4_worker_module.py")
    return {f: sha(ROOT / f) for f in paths}


def freeze(candidate, probe, stages, pilot, audit, first_panel):
    hw = load_resource()
    dependencies = model.resources(hw)
    p = model.load_profile(hw, dependencies, candidate)
    if (p["probe_id"], p["stage_probe_id"], p["hca_audit_id"]) != (probe["id"], stages["id"], audit["id"]):
        raise ValueError("the calibration sources changed")
    docs = {v: verified(ROOT / "configs/suites/v4" / name) for v, name in CATALOGS.items()}
    used = {tuple(r["past"]) for source in (probe, stages, pilot) for r in source["rows"]}
    used.update(tuple(r["past"]) for r in first_panel["cases"])
    rows = []
    for i, (b, length) in enumerate(PANEL):
        pattern = RAGGED.get(i, (length,))
        past = tuple(pattern[j % len(pattern)] for j in range(b))
        if past in used:
            raise ValueError("holdout shape appears in calibration or pilot data")
        for variant, catalog in docs.items():
            anchor = min(catalog["rows"], key=lambda r: (abs(r["batch"] - b), abs(r["past"] - length), r["row"]))
            estimate = model.estimate(variant, past, hw, p, dependencies)
            rows.append(dict(shape(variant, past), id=f"{variant}-{i:02}", anchor=anchor,
                             worker_trace=i in WITNESSES, forecast=estimate))
    body = dict(cases=rows, sources=lock_sources(), profile=p, probe_id=probe["id"], audit_id=audit["id"],
                stage_probe_id=stages["id"], pilot_id=pilot["id"], earlier_panel_id=first_panel["id"],
                catalog_ids={v: d["id"] for v, d in docs.items()})
    return dict(body, id=digest(body))


def find(events, name):
    return [event for event in events if name in event["kernel"]]


def verify_trace(variant, row):
    local = row["launches"]
    worker = row["worker_trace"]
    observed = worker["launches"]
    heads = "head64::flash_fwd_splitkv_mla_fp8_sparse_kernel"
    own, = find(local, heads)
    cores = find(observed, heads)
    if worker["graphs"] != 1 or len(cores) != 3:
        raise ValueError("expected one native mixed FULL replay with three FlashMLA cores")
    layer = 1 if variant == "csa" else 2
    core = cores[layer]
    if own["launch"] != core["launch"]:
        raise ValueError("native replay and worker launched different FlashMLA cores")
    before, after = cores[layer-1]["start_us"], core["start_us"]
    window = [x for x in observed if before < x["start_us"] < after]
    local_update, = find(local, "fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel")
    actual_update, = find(window, "fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel")
    if actual_update["launch"] != local_update["launch"]:
        raise ValueError("window KV update differs from worker")
    if variant == "csa":
        for name in (MAIN, INDEX, "sm100_paged_mqa_logits"):
            native, = find(local, name)
            actual, = find(window, name)
            if native["launch"] != actual["launch"]:
                raise ValueError(f"{name} native launch differs from worker")
        index, = find(window, INDEX)
        main, = find(window, MAIN)
        scan, = find(window, "sm100_paged_mqa_logits")
        if index["stream"] == main["stream"] or max(index["start_us"] + index["us"], main["start_us"] + main["us"]) > scan["start_us"] + .35:
            raise ValueError("worker did not join the CSA writer streams before scanning")
    if len(find(local, "sm100_fp8_fp4_gemm_1d1d_impl")) != (5 if variant == "csa" else 4):
        raise ValueError("missing or duplicate DeepGEMM projection in native layer")


def score(frozen, observed):
    if observed["forecast_id"] != frozen["id"] or not matches_source(frozen, lock_sources()):
        raise ValueError("the module holdout no longer matches its forecast")
    if observed["setup"]["capture_sizes"] != frozen["profile"]["capture_sizes"]:
        raise ValueError("worker capture bucket policy changed")
    results, details, controls = {}, [], {}
    for f, a in zip(frozen["cases"], observed["rows"], strict=True):
        v, p = f["variant"], f["forecast"]
        writes = len(f["past"]) + 2 * p["new_compressed_records"]
        if (a["case"], a["graph_batch"], a["mode"], a["committed_cache_records"], a["finite"]) != (
                f["id"], p["graph_batch"], "FULL", writes, True):
            raise ValueError(f"worker shape, graph or state mismatch at {f['id']}")
        if f["worker_trace"]:
            verify_trace(v, a)
        actual = median(a["samples_us"])
        absolute, = ape([p["latency_us"]], [a["samples_us"]])
        details.append(dict(case=f["id"], variant=v, estimate_us=p["latency_us"], measured_us=actual,
                            ape=absolute, graph_batch=p["graph_batch"], committed_cache_records=writes,
                            worker_trace=f["worker_trace"]))
        controls[f["id"]] = (a["samples_us"], p["latency_us"])
    for v, pairs in PAIRS.items():
        group = [x for x in details if x["variant"] == v]
        contrasts = []
        for i, j in pairs:
            a, ap = controls[f"{v}-{i:02}"]
            b, bp = controls[f"{v}-{j:02}"]
            contrasts.append(dict(before=i, after=j, **compare(a, b, {"module": ap}, {"module": bp})))
        direction = direction_summary(contrasts, "module")
        summary = percentiles([g["ape"] for g in group])
        results[v] = dict(n=len(group), **summary, direction=direction, pairs=contrasts,
                          traced=sum(g["worker_trace"] for g in group),
                          passed=len(group) == 24 and summary["p50"] < 15 and summary["p90"] < 30 and direction["passed"])
    body = dict(frozen_id=frozen["id"], observed_id=observed["id"], groups=results, details=details)
    return dict(body, id=digest(body))


def publish(frozen, report):
    if frozen["id"] != report["frozen_id"]:
        raise ValueError("the module score is from a different forecast")
    passing = [v for v, stats in report["groups"].items() if stats["passed"]]
    if not passing:
        raise ValueError("no tested module route passed")
    body = {k: v for k, v in frozen["profile"].items() if k != "id"}
    body["verified_variants"] = passing
    return dict(body, id=digest(body))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action, args in (("freeze", ("candidate", "probe", "stages", "pilot", "audit", "first_panel", "out")),
                         ("score", ("frozen", "observed", "out")), ("publish", ("frozen", "report", "out"))):
        sub = subs.add_parser(action)
        for arg in args:
            sub.add_argument(arg, type=Path)
    a = parser.parse_args()
    if a.action == "freeze":
        result = freeze(a.candidate, verified(a.probe), verified(a.stages), verified(a.pilot), verified(a.audit),
                        verified(a.first_panel))
    elif a.action == "score":
        result = score(verified(a.frozen), verified(a.observed))
    else:
        result = publish(verified(a.frozen), verified(a.report))
    persist(a.out, result)
