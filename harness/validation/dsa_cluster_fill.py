"""Independent confirmation after adding a single-wave service parameter."""
import argparse
from pathlib import Path

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.microarch import dsa_cluster_fill as cluster
from attention_sim.microarch import dsa_pipeline as pipe
from attention_sim.paths.dsa.prefill_core import predict
from harness.native import persist, sha
from harness.validation import dsa_pipeline as initial
from harness.validation.dsa_prefill_core import problem
from harness.validation.dsa_prefill_indexer import RAW, REPORT
from harness.validation.dsa_prefill_resource import directions, score_times
from harness.validation.dsa_resource_cases import COUNTS, VARIANTS, operands
from harness.validation.mla_eval import verified

ROWS = (49, 71, 151)
VALID = (127, 128, 129, 511, 512, 513, 767, 768, 769)


def controls(rows_axis, valid_axis):
    base, profile = cluster.profiles()
    records = []
    for rows in rows_axis:
        for k in valid_axis:
            for variant in VARIANTS:
                _, _, slots = operands(rows, k, variant)
                w = cluster.fused([k]*rows, int(np.unique(slots).size), base, profile)
                records.append(dict(rows=rows, k=k, variant=variant, prediction=w))
    return records


def freeze():
    shapes = [(1,n) for n in (19,47,69,72,77,79,123,132,251,261,517,787,
                                2101,2377,2971,3547,4021,4127,4973,6581,7823)]
    shapes += [(9,n) for n in (127,128,129)]
    shapes += [(2,36),(5,15),(11,41),(41,79),(79,97),(2,2903),(3,2621),(2,3889)]
    used = set()
    for name in (*initial.ARCHIVES, "pipeline_holdout.json", "prefill_core_primitives.json",
                 "prefill_module_primitives.json","prefill_index_primitives.json",
                 "prefill_index_holdout.json","prefill_module_holdout.json"):
        used.update(tuple(r.get("shape") or (r["batch"],r["length"])) for r in verified(RAW/name)["rows"])
    if used.intersection(shapes) or len(set(shapes)) != len(shapes):
        raise ValueError(("overlapping confirmation shapes",used.intersection(shapes)))
    rows = []
    for b,n in shapes:
        methods = initial.predictions(b,n)
        rows.append(dict(shape=[b,n], seed=59139+b*137+n, prediction=predict(dict(problem(b,n),model="resource")),
                         comparators=methods))
    doc = dict(rows=rows, case_axes=dict(rows=list(ROWS),valid=list(VALID)),
               interventions=controls(ROWS,VALID), previous=controls(initial.NEW_ROWS, initial.NEW_K),
               archive=controls((37,148,296),COUNTS), model_sha=sha(cluster.__file__),
               pipeline_sha=sha(pipe.__file__), profile_id=cluster.profiles()[1]["id"],
               targets=dict(p50=15,p90=30,direction_pct=85,min_decisive=20,archive_tiles_correct=23))
    return dict(doc,id=digest(doc))


def score(lock, measurement, cases):
    lock, actual, controls = map(verified, (lock,measurement,cases))
    if actual["forecast_id"] != lock["id"] or controls["forecast_id"] != lock["id"]:
        raise ValueError("wrong confirmation forecast")
    if (sha(cluster.__file__),sha(pipe.__file__),cluster.profiles()[1]["id"]) != (
        lock["model_sha"],lock["pipeline_sha"],lock["profile_id"]):
        raise ValueError("confirmation model differs from release")
    new = []
    for a,f in zip(actual["rows"],lock["rows"],strict=True):
        if a["shape"]!=f["shape"] or a["route"]!="sparse_mqa":
            raise ValueError("native shape or route mismatch")
        new.append((a,dict(**f["comparators"],cluster=f["prediction"])))
    groups = {"fresh":score_times(new)}
    for name,long in (("short",False),("long",True)):
        groups[name] = score_times([v for v in new if (v[0]["shape"][1]>2048)==long])
    for name in (*initial.ARCHIVES,"pipeline_holdout.json"):
        rows = []
        for a in verified(RAW/name)["rows"]:
            if a["route"]=="sparse_mqa":
                b,n = a["shape"]
                rows.append((a,dict(**initial.predictions(b,n),cluster=predict(dict(problem(b,n),model="resource")))))
        groups[name] = score_times(rows)
    pairs = dict(fresh=directions(lock,controls,ROWS,VALID))
    for key,file,rows,ks in (("archive","prefill_resource_cases.json",(37,148,296),COUNTS),
                             ("previous","pipeline_cases.json",initial.NEW_ROWS,initial.NEW_K)):
        pairs[key] = directions(dict(interventions=lock[key]),verified(RAW/file),rows,ks)
    err = groups["fresh"]["cluster/linked"]
    gates = dict(accuracy=err["p50"]<=15 and err["p90"]<=30,
                 archive_tile=pairs["archive"]["summary"]["tile"]["correct"]>=23)
    for key, result in pairs.items():
        s=result["summary"]["all"]
        gates[key+"_direction"]=s["decisive"]>=20 and s["correct"]>=0.85*s["decisive"]
    doc=dict(forecast_id=lock["id"],measurement_id=actual["id"],cases_id=controls["id"],
             accuracy=groups,directions=pairs,gates=gates,
             bottleneck_coverage=dict(classified=sum(f["prediction"]["attention_resources"]["bottleneck"]!="undetermined"
                                                     for f in lock["rows"]),total=len(new)))
    return dict(doc,id=digest(doc))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("profile","freeze","score"))
    parser.add_argument("out",type=Path)
    parser.add_argument("files",nargs="*",type=Path)
    a=parser.parse_args()
    if a.action=="profile":
        from harness.calibration.dsa_pipeline import build_cluster
        result=build_cluster(RAW/"pipeline_primitives.json")
    elif a.action=="freeze":
        result=freeze()
    else:
        files=a.files or [REPORT/"cluster_frozen.json",RAW/"cluster_holdout.json",RAW/"cluster_cases.json"]
        if len(files)!=3:
            parser.error("score requires forecast, native holdout and interventions")
        result=score(*files)
    persist(a.out,result)
