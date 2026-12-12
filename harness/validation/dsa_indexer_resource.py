"""Freeze, measure and gate the prepared B200 DSA decode indexer resource model."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from math import log2
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa import indexer as legacy
from attention_sim.paths.dsa import decode_indexer as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.dsa_indexer_resource import selection_name
from harness.collect import worker_attention
from harness.native import persist, sha
from harness.suites.mla_suite import ROOT
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.worker_paged_decode import compare, direction_summary


CATALOG = ROOT / "configs/suites/ops_simu.csv.gz"
LEGACY_RAW = ROOT / "data/raw/b200/dsa"
WORKER_PILOT = (1, 63, 64, 65, 96)
CACHE_SHAPES = ((1, 3001), (4, 9051), (8, 17017), (16, 25013), (32, 9001), (63, 7289), (65, 6007), (96, 13007))
CONFIRM_CACHE = ((1, 3117), (4, 9193), (8, 17141), (16, 25291), (32, 9151), (63, 7373), (65, 6121), (96, 13211))


def worker(work, out):
    rows = [dict(id=f"dsa-b{b}", kind="dsa", phase="decode", q=1, p=258, b=b, cache_block_size=64) for b in WORKER_PILOT]
    if any(not (work / f"{row['id']}.json").is_file() for row in rows):
        worker_attention.run(rows, work, 1, True, retry_errors=True)
    observations = []
    for row in rows:
        path = work / f"{row['id']}.json"
        recorded = json.loads(path.read_text())
        if "error" in recorded or recorded["case"] != row:
            raise ValueError(f"invalid worker survey case {path}")
        trace, = (work / "traces").rglob(f"case-{row['id']}-0*.pt.trace.json.gz")
        _, steps, partitions = worker_attention.gpu_events(trace)
        operations, graphs = partitions[-1]
        b = row["b"]
        if steps[-1][0] != (0, 0, b, b) or graphs != 1 or recorded["page_size"] != model.PAGE:
            raise ValueError("worker changed the native DSA decode contract")
        scan, = [op for op in operations if "deep_gemm::sm100_paged_mqa_logits" in op["name"]]
        meta, = [op for op in operations if "sm100_paged_mqa_logits_metadata" in op["name"]]
        select, = [op for op in operations if any(tag in op["name"] for tag in ("cooperative_topk", "FilteredTopK", "sampled_topk"))]
        launch = worker_attention.launch_geometry(select)
        effective = launch["grid"][0]
        if not b <= effective or selection_name(select["name"]) != model.selection_route(effective, 259)[1]:
            raise ValueError("unknown DSA worker selector launch")
        observations.append(dict(batch=b, launch_rows=effective, length=259, graph_launches=graphs,
                                 native=[dict(kernel=op["name"], launch=worker_attention.launch_geometry(op)) for op in (meta, scan, select)],
                                 row_sha256=sha(path)))
    doc = dict(vllm="0.32.0", page_size=model.PAGE, rows=observations)
    persist(out, dict(doc, id=digest(doc)))


def panel(probe, dispatch, *, confirmation=False):
    used = {tuple(r["shape"]) for r in probe["rows"] + dispatch["rows"]}
    used.update(tuple(r["shape"]) for r in verified(LEGACY_RAW / "holdout.json")["rows"])
    used.update((r["batch"], r["length"]) for r in verified(LEGACY_RAW / "primitives.json")["rows"])
    used.update((*CACHE_SHAPES, *((b, 259) for b in WORKER_PILOT)))
    if confirmation:
        used.update(CONFIRM_CACHE)
        used.update(tuple(r["shape"]) for r in panel(probe, dispatch))
    catalog = {}
    with gzip.open(CATALOG, "rt") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "generation" and r["B200"] == "1" and r["query"] == "1" and r["window"] == "0":
                catalog.setdefault((int(r["batch"]), int(r["past"]) + 1), r["id"])
    rows = []
    for b in (1, 4, 16, 32, 64, 65, 128):
        anchor = 64 if b == 65 else b
        for hint in (128, 2048, 8192, 32768 if b <= 64 else 65532):
            origins = [(length, ref) for (batch, length), ref in catalog.items() if batch == anchor and length <= model.CAPACITY]
            choices = [(n, n + d, ref) for n, ref in origins for d in (0, -1, 1, -3, 3, -7, 7, -17, 17, -31, 31)
                       if 1 <= n + d < model.CAPACITY and (b, n + d) not in used]
            base, n, ref = min(choices, key=lambda r: (abs(log2(r[1] / hint)), abs(r[1] - r[0]), r[1]))
            used.add((b, n))
            rows.append(dict(shape=[b, n], catalog_shape=[anchor, base], catalog_id=ref))
    for b in ((71, 83, 108, 127) if confirmation else (70, 80, 104, 124)):
        assert (b, model.CAPACITY) not in used
        rows.append(dict(shape=[b, model.CAPACITY], catalog_shape=[128, model.CAPACITY],
                         catalog_id=catalog[128, model.CAPACITY]))
    return rows


def spec(b, n, cache="warm"):
    return dict(family="dsa", boundary="indexer", phase="decode", cache=cache,
                requests=[dict(id=str(i), past_tokens=n - 1, query_tokens=1) for i in range(b)])


def freeze(candidate, probes, dispatch, out, *, confirmation=False):
    hardware = load_resource()
    profile = model.load_indexer_profile(hardware, candidate)
    rows = panel(verified(probes), verified(dispatch), confirmation=confirmation)
    for row in rows:
        intent = spec(*row["shape"])
        row["resource"] = model.predict(intent, hardware, profile)
        row["legacy"] = legacy.predict({k: v for k, v in intent.items() if k not in ("phase", "cache")})
        if row["resource"]["status"] != "estimated" or row["legacy"]["status"] != "estimated":
            raise ValueError(f"missing prediction for {row['shape']}")
    controls = [dict(shape=[b, n], forecasts={state: model.predict(spec(b, n, state), hardware, profile)
                                              for state in ("warm", "cold")})
                for b, n in (CONFIRM_CACHE if confirmation else CACHE_SHAPES)]
    doc = dict(rows=rows, controls=controls, profile=profile, catalog_sha256=sha(CATALOG), model_sha256=sha(model.__file__))
    persist(out, dict(doc, id=digest(doc)))


def cache_controls(lock, out):
    import torch

    from benchmarks.vllm.dsa_indexer import Case, environment
    from harness.validation.dsa_resource import require_b200
    from microbench.dsa_indexer_resource import sample_cache_scan

    f = verified(lock)
    metadata = require_b200()
    eviction = torch.ones(2 * 132644864 // 4, device="cuda", dtype=torch.float32)
    rows = []
    with environment() as config:
        for control in f["controls"]:
            b, n = control["shape"]
            case = Case(config, b, n, 1391 + b + n)
            rows.append(sample_cache_scan(case, eviction))
            print(b, n, [round(median(rows[-1][s]), 3) for s in ("warm", "cold")], flush=True)
    doc = dict(metadata, rows=rows, forecast_id=f["id"], protocol="same_graph_read_evict_abba")
    persist(out, dict(doc, id=digest(doc)))


def stats(rows, stage, estimator):
    actual = [row["samples_us"][stage] for row in rows]
    estimate = [row[estimator][stage] for row in rows]
    return dict(count=len(actual), ape_pct=percentiles(ape(estimate, actual)),
                abs_us=percentiles([abs(estimate - median(samples)) for estimate, samples in zip(estimate, actual, strict=True)]))


def score(lock, native, controls, out):
    f, actual, c = map(verified, (lock, native, controls))
    if (f["id"] != actual["forecast_id"] or f["id"] != c["forecast_id"] or not matches_source(f, sha(model.__file__)) or
            actual["vllm"] != "0.32.0" or c["uuid"] != actual["uuid"] or c["protocol"] != "same_graph_read_evict_abba"):
        raise ValueError("scope of the B200 samples differs from the frozen forecasts")
    rows, batches = [], defaultdict(list)
    for expected, row in zip(f["rows"], actual["rows"], strict=True):
        p = expected["resource"]
        route = p["route"]
        scan, select = row["graph"]["timeline"]
        if (row["shape"] != expected["shape"] or row["route"] != route["topk"] or
            not "sm100_paged_mqa_logits" in scan["name"] or selection_name(select["name"]) != route["topk_kernel"] or
            scan["grid"] != p["geometry"]["scan_grid"] or select["grid"] != p["geometry"]["topk_grid"] or
            row["numerics"]["checked_rows"] < 1 or row["numerics"]["score_max_abs"] > .0003 or
            any(len(samples) != 7 for samples in row["samples_us"].values())):
            raise ValueError(f"unexpected native holdout route or timing at {row['shape']}")
        forecasts = {name: dict(indexer=expected[name]["latency_us"], **expected[name]["service_us"])
                     for name in ("resource", "legacy")}
        result = dict(shape=row["shape"], kernel=route["topk_kernel"], samples_us=row["samples_us"], **forecasts)
        rows.append(result)
        batches[row["shape"][0]].append(result)

    pairs = []
    for control, row in zip(f["controls"], c["rows"], strict=True):
        forecast = control["forecasts"]
        if control["shape"] != row["shape"] or row["launch"]["grid"] != forecast["warm"]["geometry"]["scan_grid"]:
            raise ValueError("cache control geometry differs")
        pairs.append(dict(kind="cache_scan", shape=row["shape"], **compare(row["warm"], row["cold"],
                          {"resource": forecast["warm"]["service_us"]["scan"]}, {"resource": forecast["cold"]["service_us"]["scan"]})))
    for b, cohort in batches.items():
        if len(cohort) > 1:
            short, *_, long = sorted(cohort, key=lambda row: row["shape"][1])
            pairs.append(dict(kind="context_growth", batch=b, lengths=[short["shape"][1], long["shape"][1]], **compare(
                short["samples_us"]["indexer"], long["samples_us"]["indexer"],
                {name: short[name]["indexer"] for name in ("resource", "legacy")},
                {name: long[name]["indexer"] for name in ("resource", "legacy")}, worker=True)))
    direction = {kind: direction_summary([p for p in pairs if p["kind"] == kind], "resource")
                 for kind in ("cache_scan", "context_growth")}
    by_kernel = {k: [r for r in rows if r["kernel"] == k] for k in ("cooperative", "filtered", "sampled")}
    metrics = {group: {stage: {name: stats(cohort, stage, name) for name in ("resource", "legacy")}
                       for stage in ("scan", "topk", "indexer")} for group, cohort in dict(all=rows, **by_kernel).items()}
    if len(rows) != 32 or len(actual["tied_checks"]) != 7 or not any(
            r["route"] == "persistent" and r["length"] == model.CAPACITY for r in actual["tied_checks"]):
        raise ValueError("not the complete 32-shape native validation and numeric controls")
    gates = {group: m["indexer"]["resource"]["ape_pct"]["p50"] < 15 and m["indexer"]["resource"]["ape_pct"]["p90"] < 30
             for group, m in metrics.items()}
    passed = all(p["passed"] for p in direction.values()) and gates["all"]
    release = [k for k in by_kernel if passed and gates[k]]
    doc = dict(forecast_id=f["id"], rows=rows, metrics=metrics, pairs=pairs, directions=direction, verified_kernels=release)
    persist(out, dict(doc, id=digest(doc)))


def publish(lock, report, out):
    f, s = map(verified, (lock, report))
    if f["id"] != s["forecast_id"] or sha(model.__file__) != f["model_sha256"] or not s["verified_kernels"]:
        raise ValueError("DSA decode indexer has no independently verified resource path")
    p = {k: v for k, v in f["profile"].items() if k != "id"}
    p.update(verified_kernels=s["verified_kernels"], provenance=dict(p["provenance"], validation=s["id"]))
    persist(out, dict(p, id=digest(p)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    commands = {"worker": (worker, ("work", "out")), "freeze": (freeze, ("candidate", "probes", "dispatch", "out")),
                "controls": (cache_controls, ("lock", "out")), "score": (score, ("lock", "native", "controls", "out")),
                "publish": (publish, ("lock", "report", "out"))}
    for action, (_, fields) in commands.items():
        child = sub.add_parser(action)
        for f in fields:
            child.add_argument(f, type=Path)
        if action == "freeze":
            child.add_argument("--confirmation", action="store_true")
    a = p.parse_args()
    fn, fields = commands[a.action]
    opts = {"confirmation": a.confirmation} if a.action == "freeze" else {}
    fn(*(getattr(a, f) for f in fields), **opts)
