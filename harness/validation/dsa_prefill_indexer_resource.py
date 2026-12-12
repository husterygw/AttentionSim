"""Freeze and gate first-prefill indexer predictions against B200 worker traces."""

import argparse
from collections import defaultdict
import csv
import gzip
from math import log2
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa import prefill_indexer as legacy
from attention_sim.paths.dsa import prefill_indexer_resource as model
from attention_sim.hardware.resource import load_resource
from harness.collect.dsa_prefill_indexer_resource import STAGES, classify
from harness.native import persist, sha
from harness.suites.mla_suite import ROOT
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.worker_paged_decode import compare, direction_summary


CATALOG = ROOT / "configs/suites/ops_simu.csv.gz"
LEGACY_RAW = ROOT / "data/raw/b200/dsa"
WORKSPACE_CASES = ((2, 899), (3, 667), (5, 503), (7, 509), (6, 739), (9, 421))
SKIPPED_CASES = ((1, 1067), (2, 1371), (3, 1699), (4, 1963))
FIRST_PANEL_HINTS = {1: (64, 960, 3072, 7800), 2: (64, 900, 2551, 4048),
                     4: (64, 192, 550, 995), 8: (32, 112, 490, 997),
                     16: (32, 189, 499), 32: (24, 113, 249), 64: (20, 69, 123), 128: (14, 37, 62)}


def spec(b, n, budget=512):
    return dict(family="dsa", phase="prefill", boundary="indexer", logits_workspace_mib=budget,
                requests=[dict(id=str(i), query_tokens=n, past_tokens=0) for i in range(b)])


def panel(probe, pilot):
    used = {tuple(r["shape"]) for r in probe["rows"] + pilot["rows"]}
    used.update(tuple(r["shape"]) for r in verified(LEGACY_RAW / "prefill_index_holdout.json")["rows"])
    used.update((r["batch"], r["length"]) for r in verified(LEGACY_RAW / "prefill_index_primitives.json")["rows"])
    if used.intersection(SKIPPED_CASES) or used.intersection(WORKSPACE_CASES):
        raise ValueError("the predefined holdout cases overlap previous evidence")
    used.update((*WORKSPACE_CASES, *SKIPPED_CASES))
    catalog = defaultdict(dict)
    with gzip.open(CATALOG, "rt") as f:
        for row in csv.DictReader(f):
            if (row["phase"], row["past"], row["window"], row["B200"]) != ("context", "0", "0", "1"):
                continue
            b, n = int(row["batch"]), int(row["query"])
            if 1 < n and b * n <= 8192:
                catalog[b].setdefault(n, row["id"])
    rows = []
    for b, hints in FIRST_PANEL_HINTS.items():
        for hint in hints:
            choices = [(origin + offset, origin, ref) for origin, ref in catalog[b].items()
                       for offset in (0, -1, 1, -3, 3, -7, 7, -17, 17, -31, 31, -63, 63, -127, 127)
                       if 2 <= origin + offset <= 8192 // b and (b, origin + offset) not in used
                       and model.main_route(origin + offset) != "dense_mha"]
            n, anchor, ref = min(choices, key=lambda p: (abs(log2(p[0] / hint)), abs(p[0] - p[1]), p[0]))
            used.add((b, n))
            rows.append(dict(shape=[b, n], budget=512, cohort="validation", catalog_shape=[b, anchor], catalog_id=ref))
    for b, n in SKIPPED_CASES:
        rows.append(dict(shape=[b, n], budget=512, cohort="validation", source="dense-route control"))
    for b, n in WORKSPACE_CASES:
        for budget in (512, 4):
            rows.append(dict(shape=[b, n], budget=budget, cohort="workspace", source="paired same prompt"))
    return rows


def freeze(candidate, probe, pilot, out):
    hardware = load_resource()
    profile = model.load_prefill_profile(hardware, candidate)
    rows = panel(verified(probe), verified(pilot))
    for row in rows:
        b, n = row["shape"]
        budget = row["budget"]
        intent = spec(b, n, budget)
        row.update(id=f"prefill-b{b}-n{n}-mib{budget}", resource=model.predict(intent, hardware, profile),
                   legacy=legacy.predict({k: v for k, v in intent.items() if k != "phase"}))
        if row["resource"]["status"] != "estimated" or row["legacy"]["status"] != "estimated":
            raise ValueError(f"missing frozen predictions at {row['id']}")
    doc = dict(rows=rows, profile=profile, catalog_sha256=sha(CATALOG), model_sha256=sha(model.__file__))
    persist(out, dict(doc, id=digest(doc)))


def statistics(rows, stage, estimator):
    samples = [r["measurements"][stage] for r in rows]
    predicted = [r[estimator][stage] for r in rows]
    return dict(count=len(rows), ape_pct=percentiles(ape(predicted, samples)),
                abs_us=percentiles([abs(x - median(y)) for x, y in zip(predicted, samples, strict=True)]))


def paired(before, after, kind):
    return dict(kind=kind, before=before["id"], after=after["id"], **compare(
        before["measurements"]["indexer"], after["measurements"]["indexer"],
        {key: before[key]["indexer"] for key in ("resource", "legacy")},
        {key: after[key]["indexer"] for key in ("resource", "legacy")}, worker=True))


def observations(f, native, numeric):
    by_id = {row["id"]: row for report in native for row in report["rows"]}
    checks = {row["id"]: row for row in numeric["rows"]}
    if (len(by_id) != len(f["rows"]) or len(by_id) != sum(len(t["rows"]) for t in native) or set(by_id) != set(checks)):
        raise ValueError("observed case coverage does not match the frozen panel")
    rows = []
    for frozen in f["rows"]:
        key = frozen["id"]
        row, check = by_id[key], checks[key]
        resource = frozen["resource"]
        route, chunks = resource["route"]["main"], resource["geometry"]["chunk_requests"]
        b, n = frozen["shape"]
        if (row["shape"] != frozen["shape"] or row["budget"] != frozen["budget"] or len(row["samples"]) != 3 or
            check["main"] != route or check["chunks"] != chunks or check["verification"]["rows"] != (b * n if chunks else 0)):
            raise ValueError(f"native route or numeric coverage changed at {key}")
        if chunks and (check["verification"]["score_rows"] < 1 or check["verification"]["max_score_abs"] > .0006):
            raise ValueError(f"reference index score differs at {key}")
        actual = dict.fromkeys((*STAGES, "indexer", "span"))
        for stage in actual:
            actual[stage] = []
        grid = [[c["gather_ctas"], 1, 1] if s == "gather" else
                [c["tokens"], 1, 1] if s == "topk" else [148, 1, 1]
                for c in resource["geometry"]["chunks"] for s in STAGES]
        for record in row["samples"]:
            if (record["main"] != route or record["chunks"] != chunks or
                [classify(s["kernel"]) for s in record["timeline"]] != list(STAGES) * len(chunks) or
                [s["launch"]["grid"] for s in record["timeline"]] != grid):
                raise ValueError(f"native kernel topology or grouping differs at {key}")
            actual["indexer"].append(record["busy_us"])
            actual["span"].append(record["span_us"])
            for stage in STAGES:
                actual[stage].append(record["stage_us"][stage])
        if not chunks and any(actual["indexer"]):
            raise ValueError(f"skipped indexer launched work at {key}")
        models = {name: dict(indexer=frozen[name]["latency_us"], **frozen[name]["service_us"]) for name in ("resource", "legacy")}
        rows.append(dict(id=key, shape=row["shape"], budget=row["budget"], cohort=frozen["cohort"], executed=bool(chunks),
                         chunks=chunks, measurements=actual, **models))
    return rows


def score(lock, default, alternate, numeric, out):
    f, a, b, q = map(verified, (lock, default, alternate, numeric))
    if (any(t["forecast_id"] != f["id"] or t["vllm"] != "0.32.0" for t in (a, b, q)) or
        a["uuid"] != b["uuid"] or not matches_source(f, sha(model.__file__)) or
        (a["graph_mode"], b["graph_mode"]) != (model.GRAPH_MODE, model.GRAPH_MODE)):
        raise ValueError("native capture scope changed after freeze")
    rows = observations(f, (a, b), q)
    held = [r for r in rows if r["cohort"] == "validation" and r["executed"]]
    skipped = [r for r in rows if r["cohort"] == "validation" and not r["executed"]]
    if len(held) + len(skipped) != 32:
        raise ValueError("expected 32 new first-prefill validation shapes")
    metrics = {stage: {name: statistics(held, stage, name) for name in ("resource", "legacy")}
               for stage in (*STAGES, "indexer")}
    strata = defaultdict(list)
    for r in held:
        strata[r["shape"][0]].append(r)
    pairs = []
    for cohort in strata.values():
        cohort.sort(key=lambda r: r["shape"][1])
        if len(cohort) > 1:
            pairs.append(paired(cohort[0], cohort[-1], "length"))
    grouped = {(tuple(r["shape"]), r["budget"]): r for r in rows if r["cohort"] == "workspace"}
    for shape in WORKSPACE_CASES:
        pairs.append(paired(grouped[shape, 512], grouped[shape, 4], "workspace"))
    directions = {key: direction_summary([p for p in pairs if p["kind"] == key], "resource") for key in ("length", "workspace")}
    latency = metrics["indexer"]["resource"]["ape_pct"]
    passed = latency["p50"] < 15 and latency["p90"] < 30 and all(d["passed"] for d in directions.values())
    doc = dict(forecast_id=f["id"], native_ids=[a["id"], b["id"], q["id"]], rows=rows,
               checked_skips=len(skipped), metrics=metrics, pairs=pairs, directions=directions, passed=passed)
    persist(out, dict(doc, id=digest(doc)))


def publish(lock, scored, out):
    f, s = map(verified, (lock, scored))
    if s["forecast_id"] != f["id"] or sha(model.__file__) != f["model_sha256"] or not s["passed"]:
        raise ValueError("the first-prefill resource profile did not pass frozen validation")
    p = {key: val for key, val in f["profile"].items() if key != "id"}
    p["provenance"] = dict(p["provenance"], validation=s["id"])
    persist(out, dict(p, id=digest(p)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    actions = dict(freeze=(freeze, ("candidate", "probe", "pilot", "out")),
                   score=(score, ("lock", "default", "alternate", "numeric", "out")),
                   publish=(publish, ("lock", "scored", "out")))
    for action, (_, args) in actions.items():
        command = sub.add_parser(action)
        for field in args:
            command.add_argument(field, type=Path)
    a = p.parse_args()
    fn, fields = actions[a.action]
    fn(*(getattr(a, f) for f in fields))
