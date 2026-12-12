"""Three-model comparison with frozen, disjoint first-prompts and paired tile interventions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.microarch import dsa_pipeline as pipeline
from attention_sim.microarch import dsa_prefill_resource as first
from attention_sim.paths.dsa.prefill_core import predict
from harness.native import persist, sha
from harness.validation.dsa_prefill_core import problem
from harness.validation.dsa_prefill_indexer import RAW, REPORT
from harness.validation.dsa_prefill_resource import directions, score_times
from harness.validation.dsa_resource_cases import COUNTS, VARIANTS, operands
from harness.validation.mla_eval import verified

NEW_ROWS = (51, 74, 149)
NEW_K = (383, 384, 385, 639, 640, 641, 895, 896, 897)
ARCHIVES = ("prefill_core_holdout.json", "prefill_resource_holdout.json")


def predictions(b, n):
    spec = problem(b, n)
    return dict(curve=predict(spec), first=first.estimate(b, n, None, b*n),
                pipeline=pipeline.estimate(b,n,None,b*n))


def cases(row_axis, valid_axis):
    base, profile = pipeline.profiles()
    forecasts = []
    for rows in row_axis:
        for k in valid_axis:
            for variant in VARIANTS:
                _, _, slots = operands(rows, k, variant)
                worker = pipeline.fused([k]*rows, int(np.unique(slots).size), base, profile)
                forecasts.append(dict(rows=rows, k=k, variant=variant, prediction=worker))
    return forecasts


def freeze():
    shapes = [(1, n) for n in (9, 71, 73, 74, 75, 76, 119, 130, 253, 259, 513, 779,
                                 2057, 2279, 2933, 3581, 4009, 4113, 4871, 6521, 7739)]
    shapes += [(7, n) for n in (127, 128, 129)]
    shapes += [(2,37), (37,2), (3,49), (17,43), (29,137), (53,109), (91,73),
               (2,2833), (3,2593), (2,3863)]
    seen = set()
    for name in (*ARCHIVES, "prefill_module_holdout.json", "prefill_index_holdout.json",
                 "prefill_core_primitives.json", "prefill_module_primitives.json", "prefill_index_primitives.json"):
        for row in verified(RAW/name)["rows"]:
            seen.add(tuple(row.get("shape") or (row["batch"],row["length"])))
    if seen.intersection(shapes) or len(set(shapes)) != len(shapes):
        raise ValueError("holdout overlap")
    rows = []
    for b, n in shapes:
        methods = predictions(b,n)
        rows.append(dict(shape=[b,n], seed=84847+b*101+n, prediction=methods["pipeline"],
                         curve=methods["curve"], first=methods["first"]))
    doc = dict(rows=rows, model_sha=sha(pipeline.__file__), profile_id=pipeline.profiles()[1]["id"],
               case_axes=dict(rows=list(NEW_ROWS), valid=list(NEW_K)),
               interventions=cases(NEW_ROWS, NEW_K), archive_interventions=cases((37,148,296),COUNTS),
               targets=dict(p50=15, p90=30, min_directions=20, direction_pct=85, archive_tiles_correct=23))
    return dict(doc, id=digest(doc))


def score(lock, measurement, paired):
    frozen, actual, controls = map(verified, (lock, measurement, paired))
    if frozen["id"] != actual["forecast_id"] or frozen["id"] != controls["forecast_id"]:
        raise ValueError("measurement/forecast mismatch")
    if sha(pipeline.__file__) != frozen["model_sha"] or pipeline.profiles()[1]["id"] != frozen["profile_id"]:
        raise ValueError("release model does not match frozen prediction")
    groups = {}
    for name in ARCHIVES:
        rows = [(r, predictions(*r["shape"])) for r in verified(RAW/name)["rows"] if r["route"] == "sparse_mqa"]
        groups[name] = score_times(rows)
    new = []
    for r, f in zip(actual["rows"], frozen["rows"], strict=True):
        if r["shape"] != f["shape"] or r["route"] != "sparse_mqa":
            raise ValueError("native route or shape mismatch")
        new.append((r, dict(curve=f["curve"], first=f["first"], pipeline=f["prediction"])))
    groups["fresh"] = score_times(new)
    for label, long in (("short",False),("long",True)):
        groups[label] = score_times([item for item in new if (item[0]["shape"][1]>2048)==long])
    old_pairs = directions(dict(interventions=frozen["archive_interventions"]),
                           verified(RAW/"prefill_resource_cases.json"))
    new_pairs = directions(frozen, controls, NEW_ROWS, NEW_K)
    err = groups["fresh"]["pipeline/linked"]
    gates = dict(accuracy=err["p50"]<=15 and err["p90"]<=30,
                 archive_tile=old_pairs["summary"]["tile"]["correct"]>=23)
    for label, pairs in (("archive_direction",old_pairs),("fresh_direction",new_pairs)):
        stats = pairs["summary"]["all"]
        gates[label] = stats["decisive"]>=20 and stats["correct"]>=0.85*stats["decisive"]
    doc = dict(forecast_id=frozen["id"], measurement_id=actual["id"], cases_id=controls["id"],
               accuracy=groups, archive=old_pairs, fresh=new_pairs, gates=gates)
    return dict(doc, id=digest(doc))


def audit_counters(path):
    evidence = []
    with path.open() as f:
        for r in csv.DictReader(line for line in f if line.startswith('"')):
            tag = r["Kernel Name"].split("/",1)[0]
            if not tag.startswith("pipe_"):
                continue
            _, mode, reuse, cold = tag.split("_")
            work = int(r["sm__ops_path_tensor_src_bf16_dst_fp32.sum"])
            expected = 0 if mode=="gather" else 74*1024*2*128*(576+512)
            if work != expected:
                raise ValueError(f"tensor work mismatch in {tag}: {work} vs {expected}")
            evidence.append(dict(mode=mode, reuse=int(reuse), cold=int(cold), tensor_flops=work,
                                 dram_read_bytes=int(r["dram__bytes_read.sum"]),
                                 l2_read_sectors=int(r["lts__t_sectors_op_read.sum"])))
    grid = {(r["mode"],r["reuse"],r["cold"]) for r in evidence}
    expected = {(mode,reuse,cold) for mode in ("gather","compute","serial","overlap")
                for reuse in (0,1) for cold in (0,1)}
    if grid != expected or len(evidence)!=len(grid):
        raise ValueError("counter grid incomplete")
    doc = dict(source=sha(path), rows=evidence)
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("profile","freeze","score","counters"))
    p.add_argument("out", type=Path)
    p.add_argument("files", nargs="*", type=Path)
    a = p.parse_args()
    if a.action == "profile":
        from harness.calibration.dsa_pipeline import build
        result = build(RAW/"pipeline_primitives.json")
    elif a.action == "freeze":
        result = freeze()
    elif a.action == "counters":
        if len(a.files)!=1:
            p.error("counters requires the Nsight Compute CSV")
        result = audit_counters(a.files[0])
    else:
        inputs = a.files or [REPORT/"pipeline_frozen.json", RAW/"pipeline_holdout.json", RAW/"pipeline_cases.json"]
        if len(inputs)!=3:
            p.error("score requires forecast, holdout and intervention files")
        result = score(*inputs)
    persist(a.out, result)
