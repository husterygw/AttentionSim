"""Isolated native DSA first-prefill indexer GPU primitives on B200."""

import argparse
from pathlib import Path

import torch

from attention_sim.hardware.loader import digest
from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, module
from harness.collect.dsa_prefill_indexer_resource import STAGES, classify
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist, sha
from harness.validation.dsa_resource import require_b200


PROBES = {1: (13, 47, 113, 257, 513, 765, 1009, 2055, 2567, 3101, 3971, 4609, 5635, 6901, 8131),
          2: (19, 67, 185, 341, 641, 911, 2055, 3079, 4081), 3: (255, 1023, 2501),
          4: (31, 79, 181, 385, 771, 1007), 5: (778,), 8: (29, 97, 193, 385, 765, 1001),
          16: (31, 71, 129, 253, 511), 24: (321,), 32: (23, 61, 121, 253),
          64: (29, 59, 121), 128: (13, 31, 61)}
COUNTERS = ((1, 113), (1, 1009), (1, 2055), (1, 3971), (1, 8131), (2, 2055), (2, 4081),
            (3, 2501), (4, 31), (4, 1007), (8, 1001), (16, 253), (32, 253), (64, 121), (128, 61))
def prepare(case):
    case.prepared()
    calls = case.stages()
    if tuple(stage for stage, _ in calls) != STAGES:
        raise ValueError(f"primitive fixture must execute one prepared indexer chunk at {(case.b, case.n)}")
    return [fn for _, fn in calls]


def collect(runner, metadata, out):
    rows = []
    for b, lengths in PROBES.items():
        for n in lengths:
            case = Case(runner, b, n, 3571 + 43 * b + n)
            with case.context("eager"):
                gather, scan, topk = prepare(case)
                logits = topk.args[0]

                def linked():
                    gather()
                    scores = scan()
                    topk.func(scores, *topk.args[1:], **topk.keywords)

                observed = [r for r in kernel_timings(linked, launch_details=True) if classify(r["kernel"])]
            if tuple(classify(r["kernel"]) for r in observed) != STAGES:
                raise ValueError(f"unrecognized native indexer launches at {(b, n)}: {observed}")
            rows.append(dict(shape=[b, n], logits_shape=list(logits.shape), logits_stride=logits.stride(0),
                             stages=dict(zip(STAGES, observed, strict=True))))
            print(b, n, [round(r["us"], 3) for r in observed], flush=True)
    doc = dict(metadata, protocol="native_prepared_gpu_activity", collector=sha(__file__), rows=rows)
    persist(out, dict(doc, id=digest(doc)))


def counters(runner, metadata):
    for b, n in COUNTERS:
        case = Case(runner, b, n, 3571 + 43 * b + n)
        with case.context("eager"):
            gather, scan, topk = prepare(case)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            gather()
            logits = scan()
            topk.func(logits, *topk.args[1:], **topk.keywords)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        print(f"counter {b} {n} {metadata['uuid']}", flush=True)


def selector_distribution(runner, metadata, out):
    rows = []
    for b, n in ((1, 2055), (1, 3971), (1, 5635), (2, 4081)):
        case = Case(runner, b, n, 3119 + b + n)
        with case.context("eager"):
            _, _, topk = prepare(case)
            logits = topk.args[0]
            # Keep grid, tensor addresses, causal starts and logits pitch fixed.
            original = kernel_timings(topk, launch_details=True)[0]
            logits.zero_()
            tied = kernel_timings(topk, launch_details=True)[0]
            if (original["kernel"], original["launch"]) != (tied["kernel"], tied["launch"]):
                raise ValueError("score-distribution control changed the selector")
        rows.append(dict(shape=[b, n], original=original, tied=tied))
        print(b, n, original["us"], tied["us"], flush=True)
    doc = dict(metadata, protocol="matched_topk_score_distribution", collector=sha(__file__), rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--counters", action="store_true")
    operation.add_argument("--selector-distribution", action="store_true")
    a = parser.parse_args()
    if not a.counters and a.out is None:
        parser.error("provide a timing output")
    metadata = require_b200()
    with module.runtime() as config:
        runner = Runner(config)
        if a.counters:
            counters(runner, metadata)
        elif a.selector_distribution:
            selector_distribution(runner, metadata, a.out)
        else:
            collect(runner, metadata, a.out)
