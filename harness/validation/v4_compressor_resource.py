"""Freeze, replay and score native V4.0 compressor launches and consumers."""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from attention_sim.hardware.loader import digest
from attention_sim import Options, predict
from attention_sim.paths.deepseek_v4 import compressor as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.v4_compressor_resource import INDEX, MAIN, POOL, STORE, check_launch
from harness.native import persist, sha
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles, require_b200
from harness.validation.mla_eval import verified
from harness.validation.v4_decode import ROOT, spec as base_spec
from harness.validation.worker_paged_decode import compare, direction_summary

PANELS = {
    "csa": ((1, 256), (2, 4), (4, 1024), (8, 4096), (16, 1536), (32, 8192), (64, 2048), (128, 6144)),
    "hca": ((1, 131072), (2, 128), (4, 512), (8, 2048), (16, 8192), (32, 6144), (64, 16384), (128, 32768)),
}
SUITES = {
    "csa": ROOT / "configs/suites/v4/csa_resource_catalog.json",
    "hca": ROOT / "configs/suites/v4/resource_decode_catalog.json",
}
OPTIONS = Options(model="resource")


def sources():
    paths = [Path(__file__), Path(model.__file__)]
    paths += [ROOT / p for p in ("benchmarks/vllm/v4_compressor_resource.py", "microbench/v4_compressor_resource.py",
                                "harness/calibration/v4_compressor_resource.py")]
    return {p.name if p == paths[0] else str(p.relative_to(ROOT)): sha(p) for p in paths}


def prior_shapes(route, worker, probes):
    old = {(r["past"],) * r["batch"] for r in worker["rows"]}
    old.update(tuple(r["past"]) for r in probes["rows"] if r["route"] == route)
    if route == "hca_main":
        for name in ("timing_frozen", "compressor_frozen"):
            archive = json.loads((ROOT / f"reports/b200/v4/{name}.json").read_text())
            old.update(tuple(row["past_tokens"] for row in x["spec"]["requests"]) for x in archive["cases"]
                       if x["spec"]["boundary"] == "compressor" and x["spec"]["variant"] == "hca")
    return old


def pairs(route, sources, used):
    variant = route.split("_")[0]
    r = model.ROUTES[route].ratio
    for i, (b, length) in enumerate(PANELS[variant]):
        source = min(sources, key=lambda s: (abs(s["batch"] - b), abs(s["past"] - length), s["row"]))
        for offset in range(8):
            end = max(r, (source["past"] + r - 1) // r * r) - 1 + offset * r
            # Keep every other row guarded in the two ragged, high-batch pairs.
            commit = tuple(end if i < 6 else end + (j % 5) * r - (j % 2) for j in range(b))
            zero = tuple(p - ((p + 1) % r == 0) for p in commit)
            if commit not in used and zero not in used:
                break
        else:
            raise ValueError(f"could not choose a fresh shape for {route} at batch {b}")
        used.update((zero, commit))
        combo = (route == "csa_main" and b in (1, 8)) or (route == "hca_main" and b in (1, 2))
        yield source, combo, zero, commit


def estimate_companions(route, past, own):
    variant = route.split("_")[0]
    base = base_spec(variant, past)
    core = predict(base, options=OPTIONS)
    if core["status"] != "estimated":
        raise ValueError(core)
    estimates = dict(core=core["latency_us"], critical_compressor=own)
    inputs = {"core": core["profile_id"]}
    if variant == "csa":
        idx = predict(dict(base, boundary="indexer"), options=OPTIONS)
        if idx["status"] != "estimated":
            raise ValueError(idx)
        estimates["indexer"] = idx["latency_us"]
        inputs["indexer"] = idx["profile_id"]
    return dict(profiles=inputs, service_us=estimates, total_us=sum(estimates.values()))


def freeze(worker, probes, candidate):
    hw = load_resource()
    profile = model.load_profile(hw, candidate)
    if profile["provenance"]["worker_id"] != worker["id"] or profile["provenance"]["probe_id"] != probes["id"]:
        raise ValueError("calibration sources changed")
    catalogs = {key: verified(path) for key, path in SUITES.items()}
    rows = []
    for route in model.ROUTES:
        variant = route.split("_")[0]
        used = prior_shapes(route, worker, probes)
        for i, (anchor, combo, zero, commit) in enumerate(pairs(route, catalogs[variant]["rows"], used)):
            for mode, past in (("zero", zero), ("commit", commit)):
                prediction = model.estimate(route, past, hw, profile)
                # Both CSA writers used in a combination share the candidate being frozen.
                if combo and route == "csa_main":
                    idx_comp = model.estimate("csa_index", past, hw, profile)["latency_us"]
                    combo_resource = estimate_companions(route, past, max(idx_comp, prediction["latency_us"]))
                else:
                    combo_resource = estimate_companions(route, past, prediction["latency_us"]) if combo else None
                rows.append(dict(id=f"{route}-{i}-{mode}", route=route, mode=mode, past=past, anchor=anchor,
                                 latency_us=prediction["latency_us"], service_us=prediction["service_us"],
                                 committed=prediction["geometry"]["committed"],
                                 traffic=prediction["traffic"], combination=combo_resource))
    body = dict(profile=profile, sources=sources(), catalogs={k: d["id"] for k, d in catalogs.items()}, rows=rows)
    return dict(body, id=digest(body))


def bind_reference(core, writer):
    values = core.inputs[-1][1]
    for slot in writer.dest:
        if slot >= 0:
            values[slot] = writer.dequantize(slot).to(values.dtype)


def combination_observation(operation, variant, writers, core, selected_ids=None):
    import torch
    from harness.collect.graph_time import sample
    from harness.collect.worker_attention import launch_geometry

    timings = sample(operation)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        operation()
    expected_output = core.out.clone()
    expected_ids = selected_ids.clone() if selected_ids is not None else None
    records = []
    for writer in writers:
        for slot in writer.dest:
            if slot >= 0:
                page, payload, scales = writer.record_layout(slot)
                for span in (payload, scales):
                    view = writer.storage[page, span]
                    records.append((view, view.clone()))
                    view.zero_()
    graph.replay()
    for view, expected in records:
        torch.testing.assert_close(view, expected, rtol=0, atol=0)
    torch.testing.assert_close(core.out, expected_output, rtol=.025, atol=.007)
    if expected_ids is not None:
        torch.testing.assert_close(selected_ids.sort(dim=1).values, expected_ids.sort(dim=1).values)
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    with TemporaryDirectory() as folder:
        trace = Path(folder) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    gpu = sorted((x for x in events if x.get("cat") == "kernel"), key=lambda x: x["ts"])
    if not gpu or len(gpu) % 3:
        raise ValueError("incomplete native composition replay")
    gpu = gpu[len(gpu) * 2 // 3:]
    start = gpu[0]["ts"]
    launches = [dict(kernel=e["name"].split("<", 1)[0], start_us=e["ts"] - start, duration_us=e["dur"],
                     stream=e["args"]["stream"], launch=launch_geometry(e)) for e in gpu]
    check_composition(variant, launches)
    return dict(graph_us=timings, launches=launches, checked_cache_regions=len(records), replay_numeric=True)


def check_composition(variant, events):
    def find(prefix):
        event, = (x for x in events if x["kernel"].startswith(prefix))
        return event

    def before(a, b):
        # CUPTI can include a small kernel epilogue in the preceding interval.
        return (a["start_us"] < b["start_us"]
                and a["start_us"] + a["duration_us"] <= b["start_us"] + .35)

    core = next(e for e in events if "head64::flash_fwd_splitkv" in e["kernel"])
    if variant == "hca":
        pool, store = find(POOL), find(STORE)
        if len(events) not in (4, 5) or not (before(events[0], pool) and before(pool, store) and before(store, core)):
            raise ValueError(f"unexpected HCA compressor/core graph dependencies: {events}")
        return
    main, index = find(MAIN), find(INDEX)
    mapping, = (e for e in events if e["kernel"] == "Kernel" and e["launch"]["registers per thread"] == 31
                and e["launch"]["shared memory"] == 16)
    scan = next(e for e in events if "paged_mqa_logits" in e["kernel"])
    topk = next(e for e in events if "topk" in e["kernel"])
    if (len(events) != 9 or main["stream"] == index["stream"]
            or not (before(main, scan) and before(index, scan) and before(scan, topk)
                    and before(topk, mapping) and before(mapping, core))):
        raise ValueError(f"unexpected CSA compressor/indexer/core graph dependencies: {events}")


def combine(cfg, row, layout, seed):
    import torch
    from benchmarks.vllm.v4_compressor_resource import Case as Writer
    from benchmarks.vllm.v4_csa import Prepared
    from benchmarks.vllm.v4_csa_indexer import Case as Indexer
    from benchmarks.vllm.v4_decode import Case as Decode

    route, past = row["route"], row["past"]
    stride = layout[route]["cache"]["strides"][0]
    strides = (stride, stride)
    if route == "hca_main":
        raw = [min(p + 1, 128) for p in past]
        core = Decode(raw, [(p + 1) // 128 for p in past], [(p + 1 - n) % 64 for p, n in zip(past, raw, strict=True)],
                      seed=seed, past=past, page_strides=strides)
        writer = Writer(route, past, layout[route], seed + 1, target=core.extra, page_table=core.compressed_table)
        write = writer.verify()
        bind_reference(core, writer)
        core_error = core.verify()

        def run():
            writer.run()
            core.run()

        result = combination_observation(run, "hca", (writer,), core)
        return dict(result, main=write, new_records_read=write["committed"], core_max_abs=core_error)

    indexer = Indexer(cfg, past, layout["csa_index"]["cache"]["strides"][0], seed)
    index = Writer("csa_index", past, layout["csa_index"], seed + 1, target=indexer.cache, page_table=indexer.table)
    idx_write = index.verify()
    with indexer.context():
        idx_ref = indexer.verify()
        local = [tuple(i for i in x if i >= 0) for x in indexer.out.tolist()]
        core = Prepared(past, local, strides, seed + 2, full_pool=True)
        main = Writer(route, past, layout[route], seed + 3, target=core.extra, page_table=core.meta.block_table)
        main_write = main.verify()
        bind_reference(core, main)
        core.use_indexer_output(indexer.out)
        core_error = core.verify()
        aux, start, finish = torch.cuda.Stream(), torch.cuda.Event(), torch.cuda.Event()

        def run():
            start.record()
            aux.wait_event(start)
            with torch.cuda.stream(aux):
                index.run()
                finish.record()
            main.run()
            torch.cuda.current_stream().wait_event(finish)
            indexer.run()
            core.run()

        result = combination_observation(run, "csa", (main, index), core, indexer.out)
    new_read = sum(slot >= 0 and bool((core.inputs[-1][0][i] == slot).any()) for i, slot in enumerate(main.dest))
    return dict(result, main=main_write, index=idx_write, selector=idx_ref, new_records_read=new_read,
                core_max_abs=core_error)


def collect(frozen):
    from benchmarks.vllm.v4_compressor_resource import Case
    from benchmarks.vllm.v4_csa_indexer import environment
    from harness.collect.graph_time import sample
    from microbench.v4_compressor_resource import span, stages

    if frozen["sources"] != sources():
        raise ValueError("compressor sources changed after freezing")
    meta = require_b200()
    rows = []
    layout = frozen["profile"]["layout"]
    with environment() as cfg:
        for i, r in enumerate(frozen["rows"]):
            route, past = r["route"], r["past"]
            case = Case(route, past, layout[route], 79831 + i)
            numeric = case.verify()
            taps = stages(route, case.run)
            check_launch(route, len(past), taps)
            graph = sample(case.run)
            combo = combine(cfg, r, layout, 17377 + i) if r["combination"] else None
            rows.append(dict(id=r["id"], numeric=numeric, graph_us=graph, activity_us=span(taps),
                             stages=taps, combination=combo))
            print(r["id"], round(median(graph), 3), round(median(combo["graph_us"]), 3) if combo else "", flush=True)
    body = dict(meta, frozen_id=frozen["id"], protocol="native_v4_compressor_cuda_graph", rows=rows)
    return dict(body, id=digest(body))


def score(frozen, observed):
    if not matches_source(frozen, sources()) or observed["frozen_id"] != frozen["id"]:
        raise ValueError("compressor validation provenance changed")
    details, combinations, errors, directions, zero_rows = [], [], {}, [], {}
    before = {}
    for f, r in zip(frozen["rows"], observed["rows"], strict=True):
        route, variant = f["route"], f["route"].split("_")[0]
        check_launch(route, len(f["past"]), r["stages"])
        if r["id"] != f["id"] or r["numeric"]["committed"] != f["committed"]:
            raise ValueError("incorrect native publication count")
        key = f["id"].rsplit("-", 1)[0]
        err, = ape([f["latency_us"]], [r["graph_us"]])
        errors.setdefault(route, []).append(err)
        details.append(dict(id=f["id"], predicted_us=f["latency_us"], measured_us=median(r["graph_us"]),
                            ape=err, **r["numeric"]))
        if f["mode"] == "zero":
            if f["committed"] or f["traffic"]["committed_payload_bytes"] or f["traffic"]["state_read_bytes"]:
                raise ValueError("uncommitted rows have spurious publication work")
            zero_rows[route] = zero_rows.get(route, 0) + 1
            before[key] = (f, r)
        else:
            base, event = before[key]
            delta = compare(event["graph_us"], r["graph_us"], {"resource": base["latency_us"]},
                            {"resource": f["latency_us"]})
            directions.append(dict(pair=key, route=route, **delta))
        if f["combination"]:
            combo = r["combination"]
            check_composition(variant, combo["launches"])
            if (not combo["replay_numeric"] or combo["checked_cache_regions"] != f["committed"] * (4 if variant == "csa" else 2)
                    or any(combo[k]["committed"] != f["committed"] for k in ("main", "index") if k in combo)
                    or bool(combo["new_records_read"]) != bool(f["committed"])):
                raise ValueError("unexpected publication count in the consumer graph")
            p = f["combination"]["total_us"]
            error, = ape([p], [combo["graph_us"]])
            combinations.append(dict(id=f["id"], variant=variant, predicted_us=p, measured_us=median(combo["graph_us"]),
                                     ape=error, core_max_abs=combo["core_max_abs"],
                                     new_records_read=combo["new_records_read"]))
    groups = {r: dict(n=len(v), zero_checked=zero_rows[r], **percentiles(v),
                      direction=direction_summary([x for x in directions if x["route"] == r], "resource"))
              for r, v in errors.items()}
    composed = {k: dict(n=sum(k == "all" or k == c["variant"] for c in combinations),
                        **percentiles([c["ape"] for c in combinations if k == "all" or k == c["variant"]]))
                for k in ("all", "csa", "hca")}
    passed = (set(groups) == set(model.ROUTES)
              and all(g["n"] == 16 and g["zero_checked"] == 8 and g["p50"] < 15 and g["p90"] < 30
                      and g["direction"]["passed"] for g in groups.values())
              and composed["all"]["n"] == 8
              and all(g["p50"] < 15 and g["p90"] < 30 for g in composed.values()))
    body = dict(frozen_id=frozen["id"], observed_id=observed["id"], passed=passed, groups=groups,
                composed=composed, details=details, combinations=combinations, directions=directions)
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    for command, fields in (("freeze", ("worker", "probes", "candidate", "out")), ("collect", ("frozen", "out")),
                            ("score", ("frozen", "observed", "out")), ("publish", ("frozen", "score", "out"))):
        sub = cmds.add_parser(command)
        for field in fields:
            sub.add_argument(field, type=Path)
    a = p.parse_args()
    if a.command == "freeze":
        body = freeze(verified(a.worker), verified(a.probes), a.candidate)
    elif a.command == "collect":
        body = collect(verified(a.frozen))
    elif a.command == "score":
        body = score(verified(a.frozen), verified(a.observed))
    else:
        frozen, report = verified(a.frozen), verified(a.score)
        if report["frozen_id"] != frozen["id"] or not report["passed"]:
            raise ValueError("compressor acceptance did not pass")
        body = frozen["profile"]
    persist(a.out, body)
