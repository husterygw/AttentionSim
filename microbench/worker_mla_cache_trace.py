"""Matched-order B200 FP8 MLA cache and separate-reducer diagnostics."""

import argparse
from functools import partial
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import torch

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla_fp8 import environment, quantizer
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist, sha
from harness.validation.dsa_resource import require_b200
from microbench.worker_mla import attention_bundles, fixture, STATES


CASES = ((1, 379), (2, 597), (4, 885), (8, 595), (8, 723), (16, 269), (32, 77))
ORDERS = tuple(permutations(STATES))
WRITERS = ("kv_update", "kv_update_scratch")
PROTOCOL = "all_orders_matched_writer"


def prepare(ops, eviction, state, writer):
    if state == "warm":
        ops["core"]()
    else:
        eviction.sum()
        if state == "after_kv_write":
            ops[writer]()


def collect(quant, eviction, meta, out):
    rows = []
    for b, k in CASES:
        ops, reference = fixture(b, k, quant, scratch_write=True)
        # Both destinations see every order. Swap their order across blocks.
        blocks = [(order, writer) for i, order in enumerate(ORDERS) for writer in WRITERS[i % 2:] + WRITERS[:i % 2]]

        def graph():
            for order, writer in blocks:
                for state in order:
                    prepare(ops, eviction, state, writer)
                    ops["q_core"]()

        bundles = attention_bundles(kernel_timings(graph, launch_details=True, timeline=True))
        if len(bundles) != 4 * len(blocks):
            raise ValueError("each MLA graph block must contain three measured cores and one prewarm")
        signature = [(s["kernel"], s["launch"]) for s in bundles[0]]
        if any([(s["kernel"], s["launch"]) for s in bundle] != signature for bundle in bundles):
            raise ValueError("MLA launch changed within a fixed-geometry replay")
        if len(signature) != (1 if b <= 2 else 2):
            raise ValueError("unexpected MLA reducer topology")

        observations = []
        offset = 0
        for order, writer in blocks:
            for position, state in enumerate(order):
                offset += state == "warm"
                stages = bundles[offset]
                main = stages[0]["samples_us"]
                reducer, gap = [], []
                if len(stages) == 2:
                    reducer = stages[1]["samples_us"]
                    gap = [start - end - duration for start, end, duration in zip(
                        stages[1]["starts_us"], stages[0]["starts_us"], main, strict=True)]
                observations.append(dict(order=order, position=position, state=state, writer=writer,
                                         main_us=main, reducer_us=reducer, gap_us=gap))
                offset += 1
        rows.append(dict(batch=b, length=k, page_table=ops["page_table"], slots=ops["slots"], reference=reference,
                         launch=[dict(kernel=name, launch=geometry) for name, geometry in signature], samples=observations))
        print(f"captured {b=} {k=} {len(observations)} graph positions", flush=True)
    doc = dict(meta, protocol=PROTOCOL, collector=sha(__file__), rows=rows)
    persist(out, dict(doc, id=digest(doc)))


def counters(quant, eviction, meta):
    # Repeat the identical read/append preparation around a filtered attention launch.
    conditions = (("warm", WRITERS[0]), ("cold", WRITERS[0]),
                  ("after_kv_write", WRITERS[0]), ("after_kv_write", WRITERS[1]))
    for b, k in CASES:
        ops, _ = fixture(b, k, quant, scratch_write=True)
        for state, writer in conditions:
            prepare(ops, eviction, state, writer)
            ops["q_core"]()
            prepare(ops, eviction, state, writer)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            ops["q_core"]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            label = "after_scratch_write" if writer == WRITERS[1] else state
            print(f"counter {b} {k} {label} {meta['uuid']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--counters", action="store_true")
    action.add_argument("--no-pdl", action="store_true")
    args = parser.parse_args()
    if not args.counters and args.out is None:
        parser.error("an output path is required for the timing capture")
    with environment():
        metadata = require_b200()
        quant = quantizer()
        eviction = torch.ones(2 * 132644864 // 4, device="cuda", dtype=torch.float32)
        if args.counters:
            counters(quant, eviction, metadata)
        elif args.no_pdl:
            from vllm.v1.attention.backends.mla import flashinfer_mla

            launch = partial(flashinfer_mla.trtllm_batch_decode_with_kv_cache_mla, enable_pdl=False)
            with patch.object(flashinfer_mla, "trtllm_batch_decode_with_kv_cache_mla", launch):
                collect(quant, eviction, dict(metadata, pdl="off"), args.out)
        else:
            collect(quant, eviction, metadata, args.out)
