"""Freeze and validate B200 V4.1 indexer services and their MegaAttention consumer."""

import argparse
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import decode as core
from attention_sim.paths.deepseek_v41 import indexer as model
from attention_sim.hardware.resource import load_resource
from attention_sim.state.replay import replay
from harness.native import persist, sha
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.worker_paged_decode import compare, direction_summary
from microbench.v41_decode_resource import spec as core_spec
from microbench.v41_indexer import ROUTES, spec, taps

ROOT = Path(__file__).resolve().parents[2]
PANEL = (
    (1, 9), (1, 263), (1, 523), (1, 3381), (2, 511), (2, 2089),
    (3, 1023), (3, 5059), (4, 769), (4, 4089), (5, 1291), (7, 6171),
    (8, 328), (8, 1991), (9, 536), (12, 2751), (16, 1051), (21, 6403),
    (26, 7943), (32, 359), (3, 16383), (4, 16384), (5, 16385), (7, 21929),
)
LONG_C2 = (8193, 10917, 15013, 22523)
RAGGED = {8: (6, 134, 515, 769), 13: (287, 515, 1024, 1991),
          15: (179, 512, 1053, 2751)}
CONTEXT = ((2, 127, 6113), (4, 139, 7963), (7, 277, 7221), (11, 89, 7697),
           (18, 317, 7427), (28, 239, 6979))
REUSE = ((3, 367), (6, 1633), (8, 4913), (16, 7451))


def sources():
    files = ("attention_sim/paths/deepseek_v41/indexer.py", "attention_sim/state/transaction.py",
             "attention_sim/state/replay.py", "benchmarks/vllm/v41_indexer.py", "microbench/v41_indexer.py",
             "microbench/v41_indexer_worker.py", "harness/calibration/v41_indexer.py",
             "harness/validation/v41_indexer.py")
    return {f: sha(ROOT/f) for f in files}


def core_shape(problem, profile, selections=None):
    past = [row["past_tokens"] for row in problem["requests"]]
    s = core_spec(problem["compress_ratio"], past)
    if selections is not None:
        for req, ids in zip(s["requests"], selections, strict=True):
            req["selected_indices"] = [x for x in ids if x >= 0]
    return core.shape(s, profile["graph_batches"])


def worker_state(worker):
    layers = list(worker["layers"].values())
    if ([x["ratio"] for x in layers] != [0, 2, 2, 1, 1, 1]
            or [x["kv_source"] for x in layers] != [None, 1, 1, 3, 3, 3]
            or [x["index_source"] for x in layers] != [None, 1, 1, 3, 4, 4]
            or len({layers[i]["allocation"] for i in (3, 4, 5)}) != 1
            or layers[1]["allocation"] != layers[2]["allocation"]
            or layers[3]["index"]["allocation"] != layers[4]["index"]["allocation"]):
        raise ValueError("worker layer sharing topology changed")
    summary = []
    for row in worker["rows"]:
        topk_counts = [sum("cooperative_topk" in event["kernel"] for event in stage) for stage in row["kernels"]]
        if topk_counts != [0, 1, 0, 1, 1, 0]:
            raise ValueError("worker ran a final Top-K in a Reuse layer or skipped one at a producer")
        c2, c2_reuse, c1, reindex, c1_reuse = row["values"].values()
        if c2["selected"] != c2_reuse["selected"] or reindex["selected"] != c1_reuse["selected"]:
            raise ValueError("worker did not reuse the correct selected IDs")
        steps = []
        novel = 0
        for i, (a, b, blocks, changed) in enumerate(zip(
            c2["selected"], c1["selected"], c1["candidates"], reindex["selected"], strict=True
        )):
            a, b, blocks, changed = ([j for j in ids if j >= 0] for ids in (a, b, blocks, changed))
            novel += len(set(changed)-set(b))
            n = row["past"]+1
            steps.extend((
                dict(request=str(i), group="c2", accepted=1, tokens=[
                    dict(pool_size=n//2, selected=a, layers=[dict(mode="reuse")])]),
                dict(request=str(i), group="c1", accepted=1, tokens=[
                    dict(pool_size=n, selected=b, candidate_blocks=blocks, candidate_block_size=model.BLOCK,
                         layers=[dict(mode="reindex", selected=changed), dict(mode="reuse")])]),
            ))
        events = replay({"steps": steps})
        summary.append(dict(batch=row["batch"], past=row["past"], replay_steps=len(events["steps"]),
                            c1_reindex_new_ids=novel,
                            main_allocations=[layers[i]["allocation"] for i in (1, 2, 3, 4, 5)]))
    return summary


def freeze(profile, probes, worker):
    hw = load_resource()
    mega = core.load_profile(hw)
    if (profile["probe_id"], profile["worker_id"]) != (probes["id"], worker["id"]):
        raise ValueError("freeze inputs differ from calibration")
    pasts = {tuple(r["past_tokens"] for r in x["spec"]["requests"]) for x in probes["rows"]}
    rows = []

    def add(ratio, mode, visible, ident, cohort, **metadata):
        s = spec(ratio, mode, visible)
        if tuple(n-1 for n in visible) in pasts:
            raise ValueError(f"holdout overlaps the probes: {visible}")
        q = model.estimate(model.shape(s), hw, profile)
        if (cohort == "primary" and max(visible) <= core.VISIBLE_LIMIT) or cohort == "reuse":
            c = core.estimate(core_shape(s, mega), hw, mega)
            metadata.update(combined_us=q["latency_us"]+c["latency_us"])
        rows.append(dict(id=ident, cohort=cohort, spec=s, forecast=q, **metadata))

    for ratio, mode in ROUTES:
        name = f"c{ratio}_{mode}"
        for i, (b, n) in enumerate(PANEL):
            if ratio == 2 and i >= 20:
                n = LONG_C2[i-20]
            visible = RAGGED.get(i, (n,))
            add(ratio, mode, tuple(visible[j % len(visible)] for j in range(b)), f"{name}/primary/{i}", "primary")
        for i, (b, lo, hi) in enumerate(CONTEXT):
            for level, n in (("short", lo), ("long", hi)):
                add(ratio, mode, (n,)*b, f"{name}/context/{i}/{level}", "context", pair=i, level=level)
        for i, (b, n) in enumerate(REUSE):
            add(ratio, mode, (n,)*b, f"{name}/reuse/{i}", "reuse")
    body = dict(profile=profile, core_profile_id=mega["id"], sources=sources(), worker_state=worker_state(worker), rows=rows)
    return dict(body, id=digest(body))


def collect(frozen):
    from benchmarks.vllm.v41_decode_resource import Case as Core
    from benchmarks.vllm.v41_indexer import Case
    from benchmarks.vllm.v4_csa_indexer import environment
    from harness.collect.graph_time import sample
    from harness.validation.dsa_resource import require_b200

    env = require_b200()
    hw = load_resource()
    mega = core.load_profile(hw)
    if mega["id"] != frozen["core_profile_id"] or frozen["sources"] != sources():
        raise ValueError("benchmark or core profile changed after freeze")
    rows = []
    with environment() as cfg:
        for i, case in enumerate(frozen["rows"]):
            s = case["spec"]
            ratio = str(s["compress_ratio"])
            fixture = Case(cfg, s, frozen["profile"]["layouts"][ratio], 91887+17*i)
            with fixture.context():
                if s["mode"] == "reindex":
                    # Prepare real blocks from a separate Q representing the Full producer.
                    fixture.blocks.copy_(fixture.producer_blocks())
                numeric = fixture.verify()
                obs = taps(fixture.run, fixture)
                data = dict(id=case["id"], index_us=obs["index_us"], graph_us=sample(fixture.run),
                            stages=obs["stages"], kernels=obs["kernels"], counts=numeric["counts"],
                            max_score_abs_error=numeric["max_score_abs_error"])
                if "combined_us" in case:
                    # The cooperative selector may emit equally valid IDs in
                    # a different order on another replay. Validate the live
                    # buffer that is about to reach the native mapper.
                    c = Core(core_shape(s, mega, fixture.out.tolist()), mega["layouts"][ratio])
                    c.mapping = (fixture.out, *c.mapping[1:])
                    numeric_core = c.verify()

                    def operation():
                        fixture.run()
                        c.run()

                    joined = taps(operation, fixture, core=True)
                    data.update(combined_us=sample(operation), combined_activity_us=joined["whole_us"],
                                numeric_core=numeric_core)
                    if case["cohort"] == "reuse":
                        data["reuse_us"] = sample(c.run)
                if max(fixture.visible) >= 16383 and fixture.blocks is not None:
                    data["eligible"] = [sum(min(model.BLOCK, n-j*model.BLOCK) for j in ids if j >= 0)
                                        for n, ids in zip(fixture.lengths, numeric["candidates"], strict=True)]
            print(case["id"], round(median(data["graph_us"]), 2), data.get("eligible"), flush=True)
            rows.append(data)
    body = dict(frozen_id=frozen["id"], rows=rows, **env)
    return dict(body, id=digest(body))


def score(frozen, observed):
    if observed["frozen_id"] != frozen["id"] or not matches_source(frozen, sources()):
        raise ValueError("measurements did not use the frozen model")
    held, controlled, pairs, details = {}, {}, [], []
    for f, a in zip(frozen["rows"], observed["rows"], strict=True):
        pred, name = f["forecast"], f["forecast"]["route"]
        if f["id"] != a["id"] or list(pred["geometry"]["selected"]) != a["counts"]:
            raise ValueError("observed native selection differs from frozen shape")
        latency = pred["latency_us"]
        if a.get("eligible") is not None and f["spec"]["mode"] == "reindex":
            if list(pred["geometry"]["eligible"]) != a["eligible"]:
                raise ValueError("candidate block pruning differs from modeled eligible extent")
        result = dict(id=f["id"], route=name, predicted_us=latency, actual_us=median(a["graph_us"]),
                      graph=ape([latency], [a["graph_us"]])[0], activity=ape([latency], [a["index_us"]])[0])
        if "combined_us" in f:
            result["combined"] = ape([f["combined_us"]], [a["combined_us"]])[0]
        details.append(result)
        if f["cohort"] == "primary":
            held.setdefault(name, []).append(result)
        elif f["cohort"] == "context":
            controlled.setdefault((name, f["pair"]), {})[f["level"]] = (latency, a["graph_us"])
        else:
            pairs.append(dict(route=name, kind="reuse", **compare(
                a["reuse_us"], a["combined_us"], {"resource": 0.}, {"resource": latency})))
    for (name, _), group in controlled.items():
        (a, at), (b, bt) = (group[level] for level in ("short", "long"))
        pairs.append(dict(route=name, kind="context", **compare(at, bt, {"resource": a}, {"resource": b})))
    groups = {}
    for route, points in held.items():
        metrics = {key: percentiles([x[key] for x in points if key in x]) for key in ("graph", "activity", "combined")}
        directions = [x for x in pairs if x["route"] == route]
        summary = direction_summary(directions, "resource")
        passed = len(points) == 24 and summary["passed"] and all(v["p50"] < 15 and v["p90"] < 30 for v in metrics.values())
        groups[route] = dict(n=len(points), combined_n=sum("combined" in x for x in points), **metrics,
                             direction=summary, interventions={
                                 kind: direction_summary([x for x in directions if x["kind"] == kind], "resource")
                                 for kind in ("context", "reuse")}, passed=passed)
    body = dict(frozen_id=frozen["id"], data_id=observed["id"], groups=groups, details=details,
                directions=pairs, worker_state=frozen["worker_state"])
    return dict(body, id=digest(body))


def publish(frozen, scores):
    if scores["frozen_id"] != frozen["id"] or frozen["sources"] != sources():
        raise ValueError("scores do not match the frozen indexer profile")
    profile = {k: v for k, v in frozen["profile"].items() if k != "id"}
    profile["verified_routes"] = [k for k, v in scores["groups"].items() if v["passed"]]
    if not profile["verified_routes"]:
        raise ValueError("no native indexer route passed")
    if frozen["worker_state"]:
        profile["verified_routes"].append("reuse")
    return dict(profile, id=digest(profile))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    for name, fields in (("freeze", ("profile", "probes", "worker", "out")), ("collect", ("frozen", "out")),
                         ("score", ("frozen", "data", "out")), ("publish", ("frozen", "scores", "out"))):
        child = commands.add_parser(name)
        for key in fields:
            child.add_argument(key, type=Path)
    args = p.parse_args()
    if args.command == "freeze":
        result = freeze(verified(args.profile), verified(args.probes), verified(args.worker))
    else:
        locked = verified(args.frozen)
        if args.command == "collect":
            result = collect(locked)
        elif args.command == "score":
            result = score(locked, verified(args.data))
        else:
            result = publish(locked, verified(args.scores))
    persist(args.out, result)
