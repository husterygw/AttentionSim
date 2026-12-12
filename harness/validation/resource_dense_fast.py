"""Check exact dense resource cohort replay and measure its host cost."""

import argparse
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

from attention_sim.hardware.loader import digest
from attention_sim.problem import from_shape
from attention_sim import Options, predict
from attention_sim.hardware.resource import load_resource
from harness.native import persist
from harness.resource_campaign import READY_HOLDOUT

HOST_CASES = (
    ("single_decode", (1, 32, 8, 1, 1023), "warm"),
    ("decode_148_ctas", (37, 4, 4, 1, 2047), "warm"),
    ("repeated_decode_warm", (128, 32, 8, 1, 4095), "warm"),
    ("repeated_decode_cold", (128, 32, 8, 1, 4095), "cold"),
    ("repeated_prefill_warm", (32, 32, 8, 1025, 0), "warm"),
    ("repeated_prefill_cold", (32, 32, 8, 1025, 0), "cold"),
)


def paired(spec, *, trace=False, scales=None):
    reference, fast = [predict(spec, options=Options(trace=trace, service_scale=scales, model="resource", solver=name))
                       for name in ("reference", "exact_fast")]
    if reference["status"] != "estimated" or reference != {k: v for k, v in fast.items() if k != "solver"}:
        raise ValueError(("reference and exact_fast predictions differ", spec))
    return fast["solver"]


def measure(repetitions):
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    checked = 0
    for shapes in READY_HOLDOUT.values():
        for shape in shapes:
            for cache in ("warm", "cold"):
                paired(dict(from_shape(shape), cache=cache), trace=True)
                checked += 1
    paired(from_shape((5, 32, 8, 385, 0)), trace=True,
           scales={"setup": .7, "copy_mma_handoff": 1.2, "online_softmax": .5, "memory_tier": 1.3})
    mixed = from_shape((5, 32, 8, 385, 0))
    for request, shape in zip(mixed["requests"], (1, 37, 129, 513, 821), strict=True):
        request["query_tokens"] = shape
    for name in ("reference", "exact_fast"):
        if predict(mixed, options=Options(model="resource", solver=name))["status"] != "unsupported":
            raise ValueError("ragged dense input selected the fixed resource recipe")
    results = []
    for label, shape, cache in HOST_CASES:
        spec = dict(from_shape(shape), cache=cache)
        detail = paired(spec, trace=True)
        times = {name: dict(cpu_ms=[], wall_ms=[]) for name in ("reference", "exact_fast")}
        for i in range(repetitions):
            order = tuple(times) if i % 2 == 0 else tuple(reversed(times))
            for name in order:
                options = Options(model="resource", solver=name)
                cpu, wall = process_time_ns(), perf_counter_ns()
                predict(spec, options=options)
                times[name]["wall_ms"].append((perf_counter_ns()-wall)/1e6)
                times[name]["cpu_ms"].append((process_time_ns()-cpu)/1e6)
        speedup = median(times["reference"]["cpu_ms"]) / median(times["exact_fast"]["cpu_ms"])
        results.append(dict(name=label, shape=shape, cache=cache, **detail, timings=times, cpu_speedup=speedup))
        print(label, round(speedup, 3), detail, flush=True)
    doc = dict(profile_id=load_resource()["id"], cpu_affinity=core, hardware="B200 resource profile, CPU-only execution",
               dense_holdout_cache_configurations=checked, scaled_case_equal=True, ragged_unsupported_equal=True,
               timed_pairs_per_shape=repetitions, parity="entire prediction and trace equal excluding solver accounting", rows=results)
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--repetitions", type=int, default=5)
    args = p.parse_args()
    if args.repetitions < 1:
        p.error("--repetitions must be positive")
    persist(args.out, measure(args.repetitions))
