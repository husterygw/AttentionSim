"""Freeze and verify B200 V4.1 writer stages and their native consumers."""

import argparse
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.deepseek_v41 import compressor as model, decode as core, indexer
from attention_sim.hardware.resource import load_resource
from harness.native import persist, sha
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.worker_paged_decode import compare, direction_summary
from microbench.v41_compressor import spec, stages
from microbench.v41_decode_resource import spec as core_spec
from microbench.v41_indexer import spec as index_spec

ROOT = Path(__file__).resolve().parents[2]
PANEL = ((1, 5), (1, 130), (1, 709), (2, 254), (2, 511), (3, 109),
         (3, 1281), (4, 383), (5, 1023), (6, 461), (8, 1535), (7, 697),
         (10, 255), (12, 2679), (15, 642), (16, 4095), (17, 8191), (19, 285),
         (21, 1151), (24, 3563), (26, 7679), (29, 1493), (32, 603), (31, 5221))
PAIRS = ((1, 192), (3, 292), (6, 382), (8, 786), (12, 1576), (18, 8190), (25, 2438), (32, 1538))


def sources():
    names = ("attention_sim/paths/deepseek_v41/compressor.py", "benchmarks/vllm/v41_compressor.py",
             "microbench/v41_compressor.py", "microbench/v41_compressor_worker.py",
             "harness/calibration/v41_compressor.py", "harness/validation/v41_compressor.py")
    return {name: sha(ROOT/name) for name in names}


def consumer_specs(case):
    idx = index_spec(case.ratio, "full", tuple(p+1 for p in case.past))
    attention = core_spec(case.ratio, case.past)
    return idx, attention


def freeze(profile, worker, probes):
    hw = load_resource()
    mega, idx = core.load_profile(hw), read_profile(indexer.PROFILE)
    if (profile["worker_id"], profile["probe_id"]) != (worker["id"], probes["id"]):
        raise ValueError("freeze inputs differ from calibration")
    previous = {(x["spec"]["compress_ratio"], tuple(q["past_tokens"] for q in x["spec"]["requests"]))
                for x in probes["rows"]}
    previous.update((ratio, tuple(r["past"])) for r in worker["rows"] for ratio in (1, 2))
    rows = []

    def add(ident, s, cohort, **labels):
        case = model.shape(s, profile["graph_batches"])
        key = case.ratio, case.past
        if key in previous:
            raise ValueError(f"holdout overlaps a probe, worker or other holdout case: {key}")
        previous.add(key)
        p = model.estimate(case, hw, profile, trace=True)
        p["serial_us"] = sum(p["service_us"][stage] for stage in model.STAGES)+profile["serial_graph_gap_us"]
        if labels.pop("combine", False):
            index_problem, core_problem = consumer_specs(case)
            part = indexer.estimate(indexer.shape(index_problem), hw, idx)
            tail = core.estimate(core.shape(core_problem, mega["graph_batches"]), hw, mega)
            labels["combined_us"] = p["latency_us"]+part["latency_us"]+tail["latency_us"]
        rows.append(dict(id=ident, spec=s, forecast=p, cohort=cohort, **labels))

    for ratio, name in ((1, "c1"), (2, "c2_state"), (2, "c2_publish")):
        for i, (b, p) in enumerate(PANEL):
            shape = (p,)*b if ratio == 1 else ((p//2*2,)*b)
            if name == "c2_publish":
                live = b if i%3 == 0 else max(1, b//2) if i%3 == 1 else 1
                shape = (p//2*2+1,)*live+shape[live:]
            execution = "vllm_worker" if i in (5, 11, 17, 23) else "prepared"
            add(f"{name}/primary/{i}", spec(ratio, shape, execution), "primary", combine=i%2 == 0)
    for i, (b, p) in enumerate(PAIRS):
        for label, pos in (("state", p), ("publish", p+1)):
            add(f"c2/pair/{i}/{label}", spec(2, (pos,)*b), "parity", pair=i, level=label)
    body = dict(profile=profile, core_id=mega["id"], indexer_id=idx["id"], sources=sources(), rows=rows)
    return dict(body, id=digest(body))


def collect(frozen):
    from benchmarks.vllm.v4_csa_indexer import environment
    from benchmarks.vllm.v41_compressor import Case, Pipeline
    from harness.collect.graph_time import sample
    from harness.validation.dsa_resource import require_b200

    env = require_b200()
    hw = load_resource()
    mega, idx = core.load_profile(hw), read_profile(indexer.PROFILE)
    if (frozen["core_id"], frozen["indexer_id"], frozen["sources"]) != (mega["id"], idx["id"], sources()):
        raise ValueError("model or consumer profile changed after freeze")
    data = []
    p = frozen["profile"]
    with environment() as cfg:
        for i, row in enumerate(frozen["rows"]):
            case = model.shape(row["spec"], p["graph_batches"])
            ratio = str(case.ratio)
            fixture = Case(case, p["layouts"][ratio], 79431+11*i)
            numeric = fixture.verify()
            native = stages(fixture, parallel=True)
            obs = dict(id=row["id"], **native, numeric=numeric,
                       graph_us=sample(fixture.run), serial_graph_us=sample(fixture.serial))
            if "combined_us" in row:
                idx_problem, core_problem = consumer_specs(case)
                pipeline = Pipeline(fixture, cfg, idx_problem, idx["layouts"][ratio],
                                    core.shape(core_problem, mega["graph_batches"]), mega["layouts"][ratio],
                                    91861+23*i)
                with pipeline.indexer.context():
                    obs.update(combined_numeric=pipeline.verify(), combined_us=sample(pipeline.run))
            print(obs["id"], round(median(obs["graph_us"]), 3),
                  round(median(obs["combined_us"]), 3) if "combined_us" in obs else None, flush=True)
            data.append(obs)
    body = dict(frozen_id=frozen["id"], rows=data, **env)
    return dict(body, id=digest(body))


def summarize(rows, pairs):
    accuracy = {key: percentiles([x[key] for x in rows if key in x])
                for key in ("graph", "activity", "combined")}
    direction = direction_summary(pairs, "resource")
    passed = len(rows) == 24 and direction["passed"] and all(
        r["p50"] < 15 and r["p90"] < 30 for r in accuracy.values())
    return dict(n=len(rows), combined_n=sum("combined" in x for x in rows), **accuracy,
                direction=direction, interventions={
                    kind: direction_summary([p for p in pairs if p["kind"] == kind], "resource")
                    for kind in sorted({p["kind"] for p in pairs})}, passed=passed)


def score(frozen, holdout):
    if not matches_source(frozen, sources()) or holdout["frozen_id"] != frozen["id"]:
        raise ValueError("measurements do not match the frozen writer")
    results, directions, details, parity = {}, [], [], {}
    for f, a in zip(frozen["rows"], holdout["rows"], strict=True):
        pred = f["forecast"]
        name, estimate = pred["route"], pred["latency_us"]
        if (f["id"], pred["geometry"]["publish_count"]) != (a["id"], a["numeric"]["published"]):
            raise ValueError("verification found unexpected cache publication")
        result = dict(id=f["id"], route=name, predicted_us=estimate, actual_us=median(a["graph_us"]),
                      graph=ape([estimate], [a["graph_us"]])[0], activity=ape([estimate], [a["span_us"]])[0])
        details.append(result)
        if f["cohort"] == "primary":
            if "combined_us" in f:
                result["combined"] = ape([f["combined_us"]], [a["combined_us"]])[0]
                result.update(combined_predicted_us=f["combined_us"], combined_actual_us=median(a["combined_us"]))
            results.setdefault(name, []).append(result)
            directions.append(dict(id=f["id"], kind="overlap", routes=[name], **compare(
                a["graph_us"], a["serial_graph_us"], {"resource": estimate}, {"resource": pred["serial_us"]})))
        else:
            parity.setdefault(f["pair"], {})[f["level"]] = (estimate, a["graph_us"])
    for i, pair in parity.items():
        (a, at), (b, bt) = (pair[k] for k in ("state", "publish"))
        directions.append(dict(id=i, kind="parity", routes=["c2_state", "c2_publish"],
                               **compare(at, bt, {"resource": a}, {"resource": b})))
    groups = {name: summarize(rows, [d for d in directions if name in d["routes"]]) for name, rows in results.items()}
    body = dict(frozen_id=frozen["id"], data_id=holdout["id"], groups=groups, details=details, directions=directions)
    return dict(body, id=digest(body))


def publish(frozen, scores):
    if scores["frozen_id"] != frozen["id"] or frozen["sources"] != sources():
        raise ValueError("scores do not match the frozen writer")
    profile = {k: v for k, v in frozen["profile"].items() if k != "id"}
    profile["verified_routes"] = [k for k, v in scores["groups"].items() if v["passed"]]
    if not profile["verified_routes"]:
        raise ValueError("no compressor route passed independent verification")
    return dict(profile, id=digest(profile))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for command, fields in (("freeze", ("profile", "worker", "probes", "out")), ("collect", ("frozen", "out")),
                            ("score", ("frozen", "data", "out")), ("publish", ("frozen", "scores", "out"))):
        child = sub.add_parser(command)
        for key in fields:
            child.add_argument(key, type=Path)
    args = p.parse_args()
    if args.command == "freeze":
        result = freeze(verified(args.profile), verified(args.worker), verified(args.probes))
    else:
        f = verified(args.frozen)
        if args.command == "collect":
            result = collect(f)
        elif args.command == "score":
            result = score(f, verified(args.data))
        else:
            result = publish(f, verified(args.scores))
    persist(args.out, result)
