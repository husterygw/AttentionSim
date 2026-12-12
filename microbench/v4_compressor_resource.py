"""Calibrate V4.0 compressor stages from prepared CUDA Graph probes."""

import argparse
from pathlib import Path

import torch

from attention_sim.hardware.loader import digest
from benchmarks.vllm.v4_compressor_resource import Case
from harness.collect.graph_time import sample
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist
from harness.validation.dsa_resource import require_b200
from harness.validation.mla_eval import verified

BATCHES = (1, 4, 16, 40, 80, 128)


def stages(route, operation):
    phases = ("save", "pool", "store") if route == "hca_main" else ("save", "commit")
    events = kernel_timings(operation, launch_details=True, timeline=True)
    return dict(zip(phases, events, strict=True))


def span(events):
    first, last = list(events.values())[0], list(events.values())[-1]
    return [c + d - a for a, c, d in zip(first["starts_us"], last["starts_us"], last["samples_us"], strict=True)]


def probe(worker):
    rows = []
    for route, layout in worker["layout"].items():
        r = 128 if route == "hca_main" else 4
        for b in BATCHES:
            for mode in ("zero", "first", "later", "half"):
                if b == 1 and mode == "half":
                    continue
                if mode == "zero":
                    past = [4*r-3] * b
                elif mode == "first":
                    past = [r-1] * b
                elif mode == "later":
                    past = [5*r-1] * b
                else:
                    past = [((3+i%5)*r-1 if i%2 == 0 else (3+i%5)*r-3) for i in range(b)]
                case = Case(route, past, layout, 5517+b)
                taps = stages(route, case.run)
                rows.append(dict(route=route, past=past, stages=taps, graph_us=sample(case.run)))
                print(route, b, mode, [round(s["us"], 3) for s in taps.values()], flush=True)
    doc = dict(require_b200(), worker_id=worker["id"], protocol="native_compressor_stage_timings", rows=rows)
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("worker", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        persist(a.out, probe(verified(a.worker)))
