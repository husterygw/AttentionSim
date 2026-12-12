"""Independent DeepSeek-V3.2 decode indexer probes on B200."""

import argparse
from itertools import product
from pathlib import Path

import torch

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.vllm.dsa_indexer import Case, environment
from harness.native import persist, sha
from harness.validation.dsa_resource import require_b200


PROBE_BATCHES = (1, 4, 16, 40, 64, 65, 96, 128)
PROBE_LENGTHS = (65, 511, 2047, 2049, 8193, 16385, 32769, 49153, 65535)
COUNTER_SHAPES = ((1, 65), (1, 2049), (1, 16385), (8, 257), (16, 2049), (16, 16385),
                  (40, 8193), (64, 65), (64, 8193), (65, 2049), (65, 49153), (96, 32769),
                  (96, 65533), (128, 65), (128, 8193), (128, 49153), (128, 65535))
COLD_SHAPES = {(1, 16385), (16, 16385), (64, 8193), (128, 65535)}
EXTRA_COUNTER_SHAPES = ((65, 32767), (65, 32771), (65, 65536), (96, 8193), (112, 65536))
DISPATCH_SHAPES = {
    1: (2048, 4095, 8191, 12287, 16381, 16387, 20481, 32767, 65535),
    16: (2048, 8197, 12287, 16381, 16387, 24577),
    64: (2048, 8197, 12287, 16381, 16387, 24577),
    65: (2048, 8197, 12287, 16381, 16387, 24577, 32767, 32771, 49151, 49155, 57343, 57347, 65535, 65536),
    96: (24577, 32767, 49155, 57347, 65536),
    112: (57347, 65533, 65536),
}
COOPERATIVE_BOUNDARY_BATCHES = (4, 5, 8, 9, 16, 17, 24, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 63, 64)
READINESS_SHAPES = ((1, 2001), (1, 4101), (1, 9003), (4, 1201), (4, 7121), (4, 14071),
                    (8, 523), (8, 3103), (8, 14563), (16, 1801), (16, 13009), (32, 1117), (48, 9019))


def collect(cfg, meta, out):
    rows = []
    for b, n in sorted(set(product(PROBE_BATCHES, PROBE_LENGTHS)) | set(COUNTER_SHAPES)):
        case = Case(cfg, b, n, 8591 + 71 * b + n)
        with case.context():
            timing = dict(scan=samples(case.scan), topk=samples(case.topk))
        rows.append(dict(shape=[b, n], route=case.route, samples_us=timing, logits_stride=case.logits.stride(0),
                         schedule_shape=list(case.schedule.shape)))
        print(b, n, case.route, flush=True)
    doc = dict(meta, protocol="detached_cuda_events", collector=sha(__file__), rows=rows)
    persist(out, dict(doc, id=digest(doc)))


def counters(cfg, meta, shapes=COUNTER_SHAPES):
    eviction = torch.ones(2 * 132644864 // 4, device="cuda", dtype=torch.float32)
    for b, n in shapes:
        case = Case(cfg, b, n, 8591 + 71 * b + n)
        with case.context():
            case.run()
            torch.cuda.synchronize()
            states = ("warm", "cold") if (b, n) in COLD_SHAPES else ("warm",)
            for state in states:
                if state == "cold":
                    eviction.sum()
                    torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                case.scan()
                if state == "warm":
                    case.topk()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                print(f"counter {b} {n} {state} {meta['uuid']}", flush=True)


def dispatch(cfg, meta, out):
    from harness.collect.mla_worker_decode import kernel_timings

    rows = []
    for b, lengths in DISPATCH_SHAPES.items():
        for n in lengths:
            case = Case(cfg, b, n, 2837 + 71 * b + n)
            with case.context():
                timing = dict(scan=samples(case.scan), topk=samples(case.topk))
            rows.append(dict(shape=[b, n], route=case.route, samples_us=timing, logits_stride=case.logits.stride(0),
                             schedule_shape=list(case.schedule.shape)))
    for row in rows:
        b, n = row["shape"]
        case = Case(cfg, b, n, 2837 + 71 * b + n)
        with case.context():
            row["launch"] = [dict(kernel=s["kernel"], launch=s["launch"])
                             for s in kernel_timings(case.topk, launch_details=True)]
        print(b, n, [s["kernel"].split("(")[0] for s in row["launch"]], flush=True)
    doc = dict(meta, protocol="detached_selection_dispatch", collector=sha(__file__), rows=rows)
    persist(out, dict(doc, id=digest(doc)))


def cooperative_geometry(cfg, meta, out):
    from harness.collect.mla_worker_decode import kernel_timings

    rows = []
    for b in COOPERATIVE_BOUNDARY_BATCHES:
        n = 315
        case = Case(cfg, b, n, b + n)
        with case.context():
            kernel, = kernel_timings(case.topk, launch_details=True)
        rows.append(dict(shape=[b, n], kernel=kernel["kernel"], launch=kernel["launch"]))
        print(b, kernel["launch"]["grid"], flush=True)
    doc = dict(meta, rows=rows, protocol="cooperative_cluster_geometry", collector=sha(__file__))
    persist(out, dict(doc, id=digest(doc)))


def sample_cache_scan(case, eviction):
    from harness.collect.mla_worker_decode import kernel_timings

    def graph():
        case.scan()
        case.scan()
        eviction.sum()
        case.scan()
        eviction.sum()
        case.scan()
        case.scan()
        case.scan()

    with case.context():
        traces = [row for row in kernel_timings(graph, launch_details=True) if "sm100_paged_mqa_logits" in row["kernel"]]
    if len(traces) != 6 or len({(row["kernel"], tuple(row["launch"]["grid"])) for row in traces}) != 1:
        raise ValueError("cache-controlled replay changed scan launch")
    return dict(shape=[case.b, case.length], launch=traces[0]["launch"], kernel=traces[0]["kernel"],
                warm=traces[1]["samples_us"] + traces[5]["samples_us"],
                cold=traces[2]["samples_us"] + traces[3]["samples_us"])


def readiness(cfg, meta, out):
    from statistics import median

    eviction = torch.ones(2 * 132644864 // 4, device="cuda", dtype=torch.float32)
    rows = []
    for b, n in READINESS_SHAPES:
        row = sample_cache_scan(Case(cfg, b, n, 13079 + 37 * b + n), eviction)
        rows.append(row)
        print(b, n, [round(median(row[state]), 3) for state in ("warm", "cold")], flush=True)
    doc = dict(meta, rows=rows, protocol="same_graph_read_evict_abba", collector=sha(__file__))
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--counters", action="store_true")
    mode.add_argument("--dispatch-counters", action="store_true")
    mode.add_argument("--dispatch", action="store_true")
    mode.add_argument("--cooperative-geometry", action="store_true")
    mode.add_argument("--readiness", action="store_true")
    a = parser.parse_args()
    if not (a.counters or a.dispatch_counters) and a.out is None:
        parser.error("provide a timing output")
    metadata = require_b200()
    with environment() as config:
        if a.counters or a.dispatch_counters:
            counters(config, metadata, EXTRA_COUNTER_SHAPES if a.dispatch_counters else COUNTER_SHAPES)
        elif a.dispatch:
            dispatch(config, metadata, a.out)
        elif a.cooperative_geometry:
            cooperative_geometry(config, metadata, a.out)
        elif a.readiness:
            readiness(config, metadata, a.out)
        else:
            collect(config, metadata, a.out)
