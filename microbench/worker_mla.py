"""Detached P32 MLA core, partial merge and cache-state probes."""

import argparse
from pathlib import Path
from statistics import median

import torch

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla_fp8 import environment, paired, quantizer
from harness.collect.mla_worker_decode import kernel_timings
from harness.collect.worker_attention import MLA_PAGED_CORE
from harness.native import persist, sha
from harness.validation.dsa_resource import require_b200


BATCHES = (1, 2, 3, 4, 8, 16, 32)
STATES = ("warm", "cold", "after_kv_write")
PROBES = {1: (11, 95, 319, 767, 1535, 3073, 6145, 7807),
          2: (11, 95, 319, 767, 1535, 3073, 4031), 3: (11, 767),
          4: (11, 95, 319, 767, 1535, 2015), 8: (11, 95, 319, 767, 991),
          16: (11, 95, 319, 479), 32: (11, 95, 191, 223)}
COUNTER_CASES = ((1, 11), (1, 319), (1, 3073), (1, 6145), (2, 767), (3, 767),
                 (4, 11), (4, 319), (4, 1535), (8, 767), (16, 319), (32, 191))
FP8_CACHE_READINESS = {4: (49, 175, 449, 701, 929, 1251, 1785), 8: (49, 175, 449, 701, 929),
                       16: (49, 175, 333, 421), 32: (49, 175, 211, 249)}


def fixture(b, k, quant=None, *, scratch_write=False):
    fp8 = quant is not None
    if fp8:
        torch.manual_seed(7711 + 97 * b + k)
    (ops, check), = paired(b, 128, k, quant, page_size=32, capture_max_length=8192, precisions=(fp8,),
                           scratch_write=scratch_write)
    verification = check()
    if not verification["within_reference_tolerance"]:
        raise ValueError(f"absorbed MLA numerical check failed at {b, k}: {verification}")
    return ops, verification


def attention_bundles(timing):
    bundles = []
    for stage in timing:
        if not MLA_PAGED_CORE.search(stage["kernel"]):
            continue
        if "fmhareduction" in stage["kernel"].lower():
            if not bundles or len(bundles[-1]) != 1:
                raise ValueError("unexpected MLA partial reduction")
            bundles[-1].append(stage)
        else:
            bundles.append([stage])
    return bundles


def sample_states(ops, eviction, *, prepare_query=False):
    groups = {state: [] for state in STATES}
    core = ops["q_core"] if prepare_query else ops["core"]
    for i in range(len(STATES)):
        order = STATES[i:] + STATES[:i]

        def graph():
            for state in order:
                if state == "warm":
                    ops["core"]()
                else:
                    eviction.sum()
                    if state == "after_kv_write":
                        ops["kv_update"]()
                core()

        all_bundles = attention_bundles(kernel_timings(graph, launch_details=True))
        if len(all_bundles) != 4:
            raise ValueError("balanced MLA graph must contain three measured bundles and a prewarm")
        offset = 0
        for state in order:
            offset += state == "warm"
            groups[state].append(all_bundles[offset])
            offset += 1
    combined = {}
    for state, bundles in groups.items():
        selected = []
        for repeats in zip(*bundles, strict=True):
            first = repeats[0]
            if any((r["kernel"], r["launch"]) != (first["kernel"], first["launch"]) for r in repeats):
                raise ValueError("MLA replay changed launch geometry")
            samples = [v for r in repeats for v in r["samples_us"]]
            selected.append(dict(first, us=median(samples), samples_us=samples))
        combined[state] = selected
    return combined


def collect(cases, out, *, forecast_id=None, fp8=False):
    meta = require_b200()
    quant = quantizer() if fp8 else None
    eviction = torch.ones(2 * 132644864 // 4, device="cuda", dtype=torch.float32)
    observations = []
    for b, k in cases:
        ops, reference = fixture(b, k, quant)
        timing = sample_states(ops, eviction, prepare_query=fp8)
        writer = [r for r in kernel_timings(ops["kv_update"], launch_details=True)
                  if "concat_and_cache_mla" in r["kernel"]]
        if len(writer) != 1:
            raise ValueError("standalone MLA append has an unexpected boundary")
        row = dict(batch=b, length=k, states=timing, writer=writer[0], reference=reference)
        if fp8:
            row["query"] = kernel_timings(ops["q_prepare"], launch_details=True)
        observations.append(row)
        print(b, k, {s: [round(x["us"], 3) for x in r] for s, r in timing.items()}, flush=True)
    doc = dict(meta, rows=observations, protocol="balanced_read_eviction", collector=sha(__file__))
    if fp8:
        doc["kv_dtype"] = "fp8_e4m3"
    if forecast_id is not None:
        doc["forecast_id"] = forecast_id
    persist(out, dict(doc, id=digest(doc)))


def counters(fp8=False):
    meta = require_b200()
    quant = quantizer() if fp8 else None
    eviction = torch.ones(2 * 132644864 // 4, device="cuda", dtype=torch.float32)
    cases = (*COUNTER_CASES, (2, 2305)) if fp8 else COUNTER_CASES
    for b, k in cases:
        ops, _ = fixture(b, k, quant)
        for state in (("warm", "cold", "after_kv_write") if (b, k) in ((1, 3073), (4, 1535), (16, 319)) else ("cold",)):
            if state == "warm":
                ops["core"]()
            else:
                eviction.sum()
                if state == "after_kv_write":
                    ops["kv_update"]()
            if fp8:
                ops["q_prepare"]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            ops["core"]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            print(f"counter {b} {k} {state} {meta['uuid']}", flush=True)


def bf16_query(out):
    """Detached BF16 concat reference for comparing precision at q_core."""
    meta = require_b200()
    rows = []
    for b in (1, 2, 4, 8, 16, 32):
        ops, _ = fixture(b, 427)
        stages = kernel_timings(ops["q_prepare"], ops["kv_update"], launch_details=True)
        concat = [s for s in stages if "CatArray" in s["kernel"]]
        if len(concat) != 1:
            raise ValueError("the BF16 Q preparation did not execute one concat")
        rows.append(dict(batch=b, length=427, query=concat[0]))
    doc = dict(meta, rows=rows, collector=sha(__file__))
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--counters", action="store_true")
    operation.add_argument("--bf16-query", action="store_true")
    operation.add_argument("--fp8-readiness", action="store_true")
    parser.add_argument("--fp8", action="store_true")
    a = parser.parse_args()
    with environment():
        if a.counters:
            counters(a.fp8)
        elif a.bf16_query:
            bf16_query(a.out)
        elif a.fp8_readiness:
            collect(((b, k) for b, lengths in FP8_CACHE_READINESS.items() for k in lengths), a.out, fp8=True)
        else:
            collect(((b, k) for b, lengths in PROBES.items() for k in lengths), a.out, fp8=a.fp8)
