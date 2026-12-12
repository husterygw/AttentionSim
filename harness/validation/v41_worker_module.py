"""Freeze and verify independent B200 V4.1 native single-layer holdouts."""

import argparse
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import worker_module as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.v41_worker_module import spec
from harness.native import persist, sha
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.worker_paged_decode import compare, direction_summary
from microbench.v41_decode_resource import CORE, MAP
from microbench.v41_worker_module import ROLES

ROOT = Path(__file__).resolve().parents[2]
PANEL = ((1, 18), (1, 70), (1, 132), (1, 516), (1, 2086), (1, 8188),
         (2, 36), (2, 132), (2, 516), (2, 1524), (3, 132), (3, 1028),
         (4, 258), (4, 678), (5, 516), (6, 468), (7, 134), (8, 36),
         (9, 198), (12, 774), (15, 386), (17, 132), (25, 258), (32, 516))
CONTEXT = ((0, 2), (1, 5), (6, 8), (7, 9), (10, 11), (12, 13))
BATCH = ((2, 21), (3, 23), (6, 17), (8, 14), (12, 22))
ROLE_PAIRS = (("swa", "c2_reuse"), ("c2_reuse", "c2_full_state"), ("c2_reuse", "c2_full_publish"),
              ("c1_reuse", "c1_reindex"), ("c1_reindex", "c1_full"))


def sources():
    names = ("attention_sim/paths/deepseek_v41/worker_module.py", "benchmarks/vllm/v41_worker_module.py",
             "harness/calibration/v41_worker_module.py", "harness/validation/v41_worker_module.py",
             "microbench/v41_worker_module.py")
    return {name: sha(ROOT/name) for name in names}


def audit_schedule(audit):
    for row in audit["rows"]:
        native = row["native"]
        events = row["worker_trace"]["launches"]
        worker_cores = [i for i, x in enumerate(events) if CORE in x["kernel"]]
        if len(worker_cores) != len(ROLES):
            raise ValueError("worker trace did not execute all six layers")
        first = 0
        for role, k in zip(ROLES, worker_cores, strict=True):
            stage = native[role]["launches"]
            j, = [i for i, e in enumerate(stage) if CORE in e["kernel"]]
            if stage[j]["launch"] != events[k]["launch"]:
                raise ValueError("native layer core grid differs from worker")
            device_output = output_signature(events, k)
            if device_output != output_signature(stage, j):
                raise ValueError("wo_a or wo_b launch differs from worker")
            signature = "fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel"
            a, = [e["launch"] for e in events[first:k] if signature in e["kernel"]]
            b, = [e["launch"] for e in stage[:j] if signature in e["kernel"]]
            if a != b:
                raise ValueError("SWA writer launch differs from worker")
            first = k+1
            commits = [e for e in stage if e["kernel"] == "_rope_quant_insert_nvfp4_kernel"]
            maps = [e for e in stage if MAP in e["kernel"]]
            scans = [e for e in stage if "::sm100_paged_mqa_logits" in e["kernel"]]
            if (len(commits), len(maps), len(scans)) != (
                int(role.endswith("full")), int(role != "swa"), int(role.endswith("full") or role == "c1_reindex")
            ):
                raise ValueError(f"unexpected native cache or index stages for {role}")


def output_signature(events, core_position):
    stream = events[core_position]["stream"]
    return [(e["kernel"], e["launch"]) for e in events[core_position+1:] if e["stream"] == stream][:3]


def freeze(p, probes, audit):
    if (p["probe_id"], p["audit_id"]) != (probes["id"], audit["id"]):
        raise ValueError("workload was built from different stage or worker evidence")
    audit_schedule(audit)
    hw = load_resource()
    parts = model.profiles(hw)
    used = {tuple(x["past"]) for d in (probes, audit) for x in d["rows"]}
    rows = []
    for i, (b, past) in enumerate(PANEL):
        base = (past,)*b
        if i in (11, 18, 20):
            base = tuple(past-2*(j%4) for j in range(b))
        mixed = (past+1,)*b if i%3 != 1 else (past+1,)*max(1, b//2)+base[max(1, b//2):]
        for values, roles in ((base, ROLES), (mixed, ("c2_full", "c2_reuse"))):
            if values in used:
                raise ValueError(f"holdout overlaps earlier samples: {values}")
            used.add(values)
            forecasts = {}
            for role in roles:
                d, mode, ix = model.parse(spec(role, values), p["graph_batches"])
                forecasts[role] = model.estimate(d, mode, ix, hw, p, parts)
            rows.append(dict(shape=i, past=values, roles=roles, forecasts=forecasts, primary=values == base))
    body = dict(profile=p, rows=rows, sources=sources())
    return dict(body, id=digest(body))


def score(f, raw):
    if raw["frozen_id"] != f["id"] or not matches_source(f, sources()) or raw["config"] != model.DIMENSIONS:
        raise ValueError("native holdout differs from frozen model")
    groups, details, pairs, scenarios = {}, [], [], {}
    for locked, measured in zip(f["rows"], raw["rows"], strict=True):
        if locked["past"] != measured["past"] or locked["roles"] != measured["roles"]:
            raise ValueError("stale or reordered native holdout")
        for role, expected in locked["forecasts"].items():
            observed = measured["native"][role]
            predicted = expected["latency_us"]
            route = expected["route"]
            if expected["graph_batch"] != observed["graph_batch"]:
                raise ValueError("worker padding differs from prediction")
            samples = observed["samples_us"]
            actual = median(samples)
            if locked["primary"] or role == "c2_full":
                row = dict(route=route, shape=locked["shape"], predicted_us=predicted, actual_us=actual,
                           ape=ape([predicted], [samples])[0])
                details.append(row)
                groups.setdefault(route, []).append(row)
                scenarios[route, locked["shape"]] = (samples, predicted)
            else:
                scenarios[route, locked["shape"], "publish"] = (samples, predicted)

    def pair(kind, before, after, *, variant=()):
        a, t = scenarios[(*before, *variant)]
        b, u = scenarios[after]
        pairs.append(dict(kind=kind, before=before, after=after, **compare(
            a, b, {"resource": t}, {"resource": u})))

    for route in groups:
        for kind, family in (("context", CONTEXT), ("batch", BATCH)):
            for a, b in family:
                pair(kind, (route, a), (route, b))
    for i in range(len(PANEL)):
        if i%3 != 1:
            pair("parity", ("c2_full_state", i), ("c2_full_publish", i))
        for a, b in ROLE_PAIRS:
            pair("role", (a, i), (b, i), variant=("publish",) if b == "c2_full_publish" else ())
    scored = {}
    for route, rows in groups.items():
        latency = percentiles([row["ape"] for row in rows])
        changes = [x for x in pairs if route in (x["before"][0], x["after"][0])]
        direction = direction_summary(changes, "resource")
        passed = len(rows) == 24 and latency["p50"] < 15 and latency["p90"] < 30 and direction["passed"]
        scored[route] = dict(count=len(rows), latency=latency, direction=direction,
                             interventions={k: direction_summary([x for x in changes if x["kind"] == k], "resource")
                                            for k in sorted({x["kind"] for x in changes})}, passed=passed)
    body = dict(frozen_id=f["id"], data_id=raw["id"], groups=scored, details=details, directions=pairs)
    return dict(body, id=digest(body))


def publish(frozen, report):
    if frozen["id"] != report["frozen_id"] or frozen["sources"] != sources():
        raise ValueError("module report belongs to different frozen geometry")
    p = {k: v for k, v in frozen["profile"].items() if k != "id"}
    p["verified_routes"] = [k for k, v in report["groups"].items() if v["passed"]]
    if not p["verified_routes"]:
        raise ValueError("no V4.1 module route passed")
    return dict(p, id=digest(p))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, args in (("freeze", ("profile", "probes", "audit", "out")), ("score", ("frozen", "data", "out")),
                         ("publish", ("frozen", "report", "out"))):
        child = sub.add_parser(action)
        for key in args:
            child.add_argument(key, type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        result = freeze(verified(a.profile), verified(a.probes), verified(a.audit))
    elif a.action == "score":
        result = score(verified(a.frozen), verified(a.data))
    else:
        result = publish(verified(a.frozen), verified(a.report))
    persist(a.out, result)
