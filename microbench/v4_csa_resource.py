"""Matched hot, cold and page-locality probes for native V4.0 CSA decode."""

import argparse
from pathlib import Path
from statistics import median

import torch

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4 import csa as model
from attention_sim.hardware.resource import load_resource
from benchmarks.vllm.v4_csa import Prepared
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist, sha
from harness.validation.dsa_resource import require_b200
from harness.validation.mla_eval import verified

BASE = ((1, 0), (1, 119), (1, 715), (1, 1993), (1, 3177), (1, 65621),
        (4, 97), (4, 769), (4, 1949), (4, 2267), (4, 17351),
        (16, 231), (16, 1039), (16, 2099), (16, 8157),
        (48, 459), (48, 1429), (48, 4369), (96, 1133), (96, 8087),
        (128, 67), (128, 2071), (128, 6577))
LOC = ((1, 28831), (4, 61027), (16, 15713), (64, 9107), (128, 5189),
       (1, 772333), (4, 260011), (16, 140367), (64, 72097))
COLD = ((1, 715), (4, 2267), (16, 8157), (96, 8087))
COUNTER = ((1, 119, "hot", False), (1, 715, "hot", False), (1, 715, "cold", False),
           (1, 28831, "hot", True), (1, 28831, "hot", False), (4, 2267, "hot", False),
           (4, 2267, "cold", False), (16, 15713, "hot", True), (16, 15713, "hot", False),
           (64, 9107, "hot", True), (64, 9107, "hot", False), (96, 8087, "hot", False),
           (96, 8087, "cold", False))


def worker_layout(worker):
    layers = worker["layout"]
    window, compressed = (layers[name] for name in ("model.layers.1.attn.swa_cache", "model.layers.1.attn"))
    return dict(window_page_stride=window["strides"][0], compressed_page_stride=compressed["strides"][0],
                compressed_page_bytes=compressed["bytes_per_page"], compressed_entries_per_page=compressed["shape"][1])


def fixture(past, indices, layout, seed):
    strides = layout["window_page_stride"], layout["compressed_page_stride"]
    return Prepared(past, indices, strides, seed)


def selections(past, clustered=False):
    return tuple(model.private_selection(p, i, clustered=clustered) for i, p in enumerate(past))


def timed(case, evict=None):
    stages = kernel_timings(case.run, evict, launch_details=True, timeline=True)
    mapper, main = stages[-2:]
    name = main["kernel"].split("<", 1)[0]
    if "head64::flash_fwd_splitkv_mla_fp8_sparse_kernel" not in name:
        raise ValueError("expected direct head64 FlashMLA")
    main["kernel"] = name
    return dict(map_indices=mapper, main=main)


def elapsed(stages):
    main, mapper = stages["main"], stages["map_indices"]
    return [end + duration - start for end, duration, start in
            zip(main["starts_us"], main["samples_us"], mapper["starts_us"], strict=True)]


def collect(meta, out, layout):
    rows = []
    evict = torch.ones(2 * load_resource()["inventory"]["l2_bytes"] // 4, device="cuda", dtype=torch.float32)
    for b, n in BASE:
        past = (n,) * b
        case = fixture(past, selections(past), layout, 350117 + n + b)
        hot = timed(case)
        cold = timed(case, evict.sum) if (b, n) in COLD else None
        rows.append(dict(past=past, hot=hot, cold=cold))
        print("stage", b, n, *(s["us"] for s in hot.values()), flush=True)
    locality = []
    for b, n in LOC:
        past = (n,) * b
        clustered, scatter = [fixture(past, selections(past, c), layout, 350117 + n + b) for c in (True, False)]
        controls = [[], []]
        for order in ((0, 1), (1, 0), (0, 1)):
            for pos in order:
                controls[pos].append(timed((clustered, scatter)[pos]))
        locality.append(dict(past=past, clustered=controls[0], scattered=controls[1]))
        print("locality", b, n, *[median(r["main"]["us"] for r in state) for state in controls], flush=True)
    doc = dict(meta, protocol="native_csa_stage_probes", collector=sha(__file__), rows=rows, locality=locality)
    persist(out, dict(doc, id=digest(doc)))


def counters(meta, layout):
    evict = torch.ones(2 * load_resource()["inventory"]["l2_bytes"] // 4, device="cuda", dtype=torch.float32)
    for b, n, state, clustered in COUNTER:
        past = (n,) * b
        case = fixture(past, selections(past, clustered), layout, 350117 + n + b)
        for _ in range(4):
            case.run()
        if state == "cold":
            evict.sum()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        case.run()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        print("counter", b, n, state, int(clustered), meta["uuid"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("worker", type=Path)
    p.add_argument("out", nargs="?", type=Path)
    p.add_argument("--counters", action="store_true")
    a = p.parse_args()
    if a.out is None and not a.counters:
        p.error("provide a timing output")
    page_layout = worker_layout(verified(a.worker))
    info = require_b200()
    with torch.inference_mode():
        if a.counters:
            counters(info, page_layout)
        else:
            collect(info, a.out, page_layout)
