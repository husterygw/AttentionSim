"""Same-schedule B200 to B300/DV projections, gated by the B200 phase holdout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa.geometry import inspect_dsa_core
from attention_sim.paths.dsa.execute import execute_sparse, load_sparse_profile
from attention_sim.hardware.resource import load_resource
from attention_sim.hardware.migration.resource import POLICIES, target_services
from harness.native import persist, sha
from harness.validation.dsa_prefill_core import problem
from harness.validation.dsa_prefill_indexer import ROOT
from harness.validation.dsa_resource import control_ids, hashed, percentiles
from harness.validation.mla_eval import verified

TARGETS = ("b300", "dv100p", "dv105")


def load_case(record, fixtures):
    batch, q = record["shape"]
    with np.load(fixtures/f"{batch}-{q}.npz", allow_pickle=False) as stored:
        ids, table = stored["ids"], stored["table"]
    if (hashed(ids), hashed(table)) != (record["ids_sha256"], record["page_table_sha256"]):
        raise ValueError((record["shape"], "target replay differs from the B200 frozen geometry"))
    spec = problem(batch, q)
    for request, selected, pages in zip(spec["requests"], ids, table, strict=True):
        request.update(selected_ids=selected, page_table=pages)
    geometry = inspect_dsa_core(spec["requests"])
    return tuple(row for request in geometry.physical_rows for row in request)


def stages(rows, hardware, profile, boundary):
    worker = execute_sparse(rows, hardware, profile)
    mapping = 0.
    if boundary == "prepared_core":
        p = profile["services"]
        mapping = p["map_one_us"] + (len(rows)-1)/p["map_rows_per_us"]
    return dict(total_us=worker["attention_us"]+mapping, attention_us=worker["attention_us"], mapping_us=mapping,
                cluster_count=worker["cluster_count"], tensor_flops=worker["tensor_flops"],
                hbm_kv_read_bytes=worker["hbm_kv_read_bytes"], resource_bounds_us=worker["resource_bounds_us"])


def project_case(task):
    boundary, record, fixtures, hardware, profile, plans = task
    if boundary == "prepared_core":
        rows = load_case(record, fixtures)
        expected = record["predictions"]["stage_candidate"]["total_us"]
        case = dict(shape=record["shape"], ids_sha256=record["ids_sha256"], page_table_sha256=record["page_table_sha256"])
    else:
        case_name, data = record
        rows = control_ids(data)
        expected = data["predictions"]["stage_candidate"]
        case = dict(case=case_name)
    base = stages(rows, hardware, profile, boundary)
    if abs(base["total_us"]-expected) > 1e-9:
        raise ValueError((case, "B200 replay diverged from the validation forecast"))
    scenarios = {}
    for sku, variants in plans.items():
        scenarios[sku] = {}
        for policy, (hw, p) in variants.items():
            result = stages(rows, hw, p, boundary)
            if result["tensor_flops"] != base["tensor_flops"]:
                raise ValueError((sku, "same recipe changed issued Tensor FLOP"))
            scenarios[sku][policy] = dict(result, ratio_to_b200=result["total_us"]/base["total_us"])
    return dict(case, boundary=boundary, b200=base, target_scenarios=scenarios)


def report(lock, scores, profile_path, fixtures, archive, workers):
    frozen, measured, archived = map(verified, (lock, scores, archive))
    if measured["forecast_id"] != frozen["id"]:
        raise ValueError("the B200 gate belongs to another campaign")
    stats = measured["stats"].get("stage_candidate", {})
    disorder = [p for p in measured["pairs"] if p["kind"].startswith("order") and p["measured_direction"]]
    correct = {name: sum(p["predicted_direction"][name] == p["measured_direction"] for p in disorder)
               for name in ("explicit", "stage_candidate")}
    if not (stats.get("native_latency_pass") and stats.get("direction_pass") and correct["stage_candidate"] > correct["explicit"]):
        raise ValueError("the candidate has not passed the B200 latency and direction gates")
    hw = load_resource()
    profile = load_sparse_profile(hw, profile_path)
    if profile["id"] != frozen["candidate_sparse_profile"]["id"]:
        raise ValueError("transfer candidate differs from the B200 forecast")
    config = ROOT/"configs/migration/dsa_sm100_targets.json"
    snapshot = json.loads(config.read_text())
    targets = snapshot["targets"]
    source = targets["b200"]
    if (source["sm"], source["l2_bytes"]) != (hw["inventory"]["sm_count"], hw["inventory"]["l2_bytes"]):
        raise ValueError("migration and measured inventories disagree on the source")
    plans = {sku: {policy: target_services(hw, profile, source, targets[sku], policy)
                   for policy in POLICIES} for sku in TARGETS}
    inputs = [("prepared_core", record) for record in frozen["native"]]
    inputs += [("fused_only", (name, frozen["controls"][name])) for name in (
        "layout-74-1968-shared-ordered", "layout-74-1968-private-ordered",
        "layout-150-1968-shared-ordered", "layout-150-1968-private-shuffled",
    )]
    tasks = ((boundary, record, fixtures, hw, profile, plans) for boundary, record in inputs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = []
        for row in pool.map(project_case, tasks):
            results.append(row)
            print(row.get("shape", row.get("case")), flush=True)
    ratios = {sku: {policy: percentiles([r["target_scenarios"][sku][policy]["ratio_to_b200"] for r in results
                                        if r["boundary"] == "prepared_core"]) for policy in POLICIES} for sku in TARGETS}
    doc = dict(source_validation_id=measured["id"], source_profile_id=profile["id"], specs_sha256=sha(config),
               target_specs=targets, policies=list(POLICIES), rows=results, prepared_core_ratio_to_b200=ratios,
               method=dict(tensor="relative BF16 peak per SM", softmax="relative total scalar rate",
                           retained_l2="same fraction of target capacity", l2_service="source proxy at target CTA count",
                           memory="relative nominal bandwidth applied either to achieved efficiency or sustained cap",
                           mapping="same startup and rate limited by relative SM and nominal memory capacity per second",
                           setup="source launch and software issue proxies; tensor and K-copy parts rescaled",
                           legality="conditional on SM100 instructions, source-compatible SMEM/TMEM and two-CTA support"),
               target_prepared_core_validation="scenario only; no matched native target measurements",
               archive_module_reference=dict(id=archived["id"], shape_count=archived["paired_bf16_tp1_module_shapes"],
                                             ratio_b300_to_b200=archived["module_ratio_b300_to_b200"],
                                             boundary=archived["archive_boundary"]))
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("freeze", "score", "profile", "fixtures", "archive", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    persist(args.out, report(args.freeze, args.score, args.profile, args.fixtures, args.archive, args.workers))
