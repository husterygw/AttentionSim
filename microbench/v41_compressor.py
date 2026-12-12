"""Measure isolated publication stages and their two-stream critical path."""

import argparse
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import compressor as model
from harness.native import persist
from harness.validation.mla_eval import verified
from microbench.v41_compressor_worker import STAGES


def spec(ratio, past, execution="prepared"):
    return dict(family="deepseek_v41", boundary="compressor", compress_ratio=ratio, execution=execution,
                requests=[dict(id=str(i), past_tokens=p) for i, p in enumerate(past)])


def worker_layouts(worker):
    layouts = {}
    if worker["protocol"] != "v41_native_compressor_worker" or worker["vllm"] != "0.32.0":
        raise ValueError("requires the native V4.1 worker publication audit")
    for row in worker["rows"]:
        for ratio, layer in row["writes"]["layers"].items():
            fields = ("main", "main_strides", "index", "index_strides")
            if ratio == "2":
                fields += ("ring", "ring_strides")
            layout = {k: layer[k] for k in fields}
            r = int(ratio)
            if (layout["main"], layout["index"]) != ([128//r, 288], [128//r, 132]):
                raise ValueError("unexpected main or index cache format")
            if ratio == "2" and layout["ring"] != [8, 1024]:
                raise ValueError("unexpected compressor ring layout")
            if layouts.setdefault(ratio, layout) != layout:
                raise ValueError("worker layouts changed during audit")
    if set(layouts) != {"1", "2"}:
        raise ValueError("requires audited C1 and C2 cache bindings")
    return layouts


def stages(fixture, *, parallel):
    from harness.collect.mla_worker_decode import kernel_timings

    fn = fixture.run if parallel else fixture.serial
    tail = kernel_timings(fn, launch_details=True, timeline=True)
    tags = dict(zip(STAGES, ("save", "main_store", "index_store"), strict=True))
    found = {}
    for event in tail:
        kernel = event["kernel"].split("<", 1)[0]
        key = tags.get(kernel, "wk")
        if key in found:
            raise ValueError(f"unexpected native publication stages: {[x['kernel'] for x in tail]}")
        event["kernel"] = kernel
        found[key] = event
    if set(found) != set(model.STAGES):
        raise ValueError(f"missing native publication stages: {[x['kernel'] for x in tail]}")
    g = model.geometry(fixture.case)
    for key, n in g["launch_ctas"].items():
        if found[key]["launch"]["grid"] != [n, 1, 1]:
            raise ValueError(f"unexpected native {key} grid: {found[key]}")
    if model.wk_route(fixture.m) not in found["wk"]["kernel"]:
        raise ValueError(f"unexpected BF16 wk dispatch {found['wk']['kernel']}")
    endpoints = list(zip(*(tuple(a+b for a, b in zip(x["starts_us"], x["samples_us"], strict=True))
                           for x in found.values()), strict=True))
    return dict(stages=found, span_us=[max(e) for e in endpoints])


def probe_cases():
    for b in (1, 2, 4, 8, 12, 16, 24, 32):
        for p in (11, 237, 2115):
            yield spec(1, (p,)*b)
        for p in (36, 322, 2246, 39, 325, 2249):
            yield spec(2, (p,)*b)
        if b > 1:
            for live in sorted({1, b//2, b-1}):
                yield spec(2, (455,)*live+(4616,)*(b-live))
    for b, p in ((3, 253), (5, 319), (7, 402), (9, 729)):
        yield spec(1, (p,)*b, "vllm_worker")
        yield spec(2, tuple(p+i%2 for i in range(b)), "vllm_worker")


def collect(worker, smoke):
    from benchmarks.vllm.v41_compressor import Case
    from harness.collect.graph_time import sample
    from harness.validation.dsa_resource import require_b200

    env = require_b200()
    layout = worker_layouts(worker)
    cases = (spec(1, (127,)), spec(2, (254, 255, 256), "vllm_worker"), spec(2, (16,)*8)) if smoke else probe_cases()
    rows = []
    for i, s in enumerate(cases):
        case = model.shape(s, worker["graph_batches"])
        fixture = Case(case, layout[str(case.ratio)], 56471+i)
        numeric = fixture.verify() if smoke else None
        isolated, parallel = (stages(fixture, parallel=use_aux) for use_aux in (False, True))
        graph = sample(fixture.run)
        rows.append(dict(spec=s, isolated=isolated, parallel=parallel, graph_us=graph,
                         serial_graph_us=sample(fixture.serial), numeric=numeric))
        print(case.ratio, case.graph_batch, model.geometry(case)["publish_count"], round(median(graph), 3),
              {k: (v["kernel"], round(v["us"], 3)) for k, v in isolated["stages"].items()}, numeric, flush=True)
    body = dict(protocol="v41_compressor_stage_probes", worker_id=worker["id"], rows=rows, **env)
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("worker", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    persist(a.out, collect(verified(a.worker), a.smoke))
