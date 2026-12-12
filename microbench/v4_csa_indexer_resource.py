"""Collect B200 CSA decode indexer phase, dispatch and memory probes."""

import argparse
from pathlib import Path

import torch

from attention_sim.hardware.loader import digest
from attention_sim.hardware.resource import load_resource
from benchmarks.vllm.v4_csa_indexer import Case, environment
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist
from harness.validation.dsa_resource import require_b200
from harness.validation.mla_eval import verified

PROBES = {
    1: (0, 15, 249, 779, 1933, 2077, 5077, 16381, 44067, 131303, 262079),
    4: (155, 1911, 5349, 14929, 46267, 113191, 227251),
    5: (417,), 8: (769, 1909, 8093, 20707, 62111, 182063), 9: (477,),
    16: (1943, 6107, 29875, 69711, 197513),
    32: (255, 2031, 4417, 16397, 32349, 65803, 134321),
    33: (453,), 34: (783,), 48: (1959, 18533, 43651, 81933),
    64: (919, 5893, 28777, 81939, 164113),
    65: (137, 1927, 2083, 10903, 32531, 60113, 65399, 65539, 75413, 117581, 245119),
    80: (379, 1843, 5507, 16451, 61227, 65439, 65543, 86333, 130927, 205663),
    96: (1967, 15337, 47347, 106213, 212551),
    128: (19, 917, 1997, 9221, 30323, 61991, 65609, 97621, 162119, 237733),
}
RAGGED = ((0, 1, 5, 1153, 8807), (255, 6627, 2009, 20903, 129, 513, 61547),
          (331, 8211, 12313, 2153, 32781) * 13, (803, 1921, 12007, 52107) * 24)
COLD = {(1, 5077), (4, 14929), (8, 62111), (16, 29875), (32, 16397),
        (64, 28777), (65, 10903), (80, 65439), (128, 237733)}
COUNTERS = ((1, 0), (1, 249), (1, 5077), (8, 62111), (16, 29875), (32, 16397),
            (64, 28777), (65, 10903), (80, 65439), (80, 65543), (128, 237733))


def stage(name):
    if "::sm100_paged_mqa_logits" in name and "metadata" not in name:
        return "scan"
    if "cooperative_topk" in name or "FilteredTopK" in name or "SampledTopK" in name or "sampled_topk" in name:
        return "topk"
    if "FillFunctor<int>" in name:
        return "clear"
    return None


def taps(operation, prefix=None):
    phases = {}
    for event in kernel_timings(operation, prefix, launch_details=True, timeline=True):
        key = stage(event["kernel"])
        if key:
            if key in phases:
                raise ValueError(f"duplicate CSA phase {key}")
            event["kernel"] = event["kernel"].split("<", 1)[0]
            phases[key] = event
    if list(phases) != ["clear", "scan", "topk"]:
        raise ValueError(f"unexpected indexer phases {list(phases)}")
    return phases


def elapsed(phases):
    first, last = phases["clear"], phases["topk"]
    return [a + d - b for a, d, b in zip(last["starts_us"], last["samples_us"], first["starts_us"], strict=True)]


def eviction():
    return torch.ones(load_resource()["inventory"]["l2_bytes"] // 2, device="cuda", dtype=torch.float32)


def collect(cfg, info, stride, out):
    evict = eviction()
    rows = []
    for past in (*(tuple([p] * b) for b, lengths in PROBES.items() for p in lengths), *RAGGED):
        b, p = len(past), max(past)
        case = Case(cfg, past, stride, 87161 + 13 * b + p)
        with case.context():
            hot = taps(case.run)
            cold = taps(case.run, evict.sum) if (b, p) in COLD else None
        rows.append(dict(past=past, hot=hot, cold=cold))
        print(b, p, [round(x["us"], 3) for x in hot.values()], hot["topk"]["kernel"], hot["topk"]["launch"]["grid"], flush=True)
    doc = dict(info, rows=rows, protocol="native_csa_indexer_split_phases", index_stride=stride)
    persist(out, dict(doc, id=digest(doc)))


def profile_counters(cfg, info, stride):
    evict = eviction()
    for b, p in COUNTERS:
        case = Case(cfg, (p,) * b, stride, 87161 + 13 * b + p)
        with case.context():
            for state in (("hot", "cold") if (b, p) in COLD else ("hot",)):
                for _ in range(3):
                    case.run()
                if state == "cold":
                    evict.sum()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                case.run()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                print("counter", b, p, state, info["uuid"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("worker", type=Path)
    p.add_argument("out", nargs="?", type=Path)
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    if not a.counters and a.out is None:
        p.error("provide an output path")
    audit = verified(a.worker)
    meta = require_b200()
    with environment() as config:
        if a.counters:
            profile_counters(config, meta, audit["layout"]["strides"][0])
        else:
            collect(config, meta, audit["layout"]["strides"][0], a.out)
