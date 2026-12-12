"""Independent vLLM BF16 expanded MLA stages with real P32 gather metadata."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.native import persist, sha


FIRST = tuple((b, q, 0) for b in (1, 2, 4, 8) for q in (17, 65, 128, 129, 256, 257, 511, 1024))
HISTORY = (
    (1, 45, 192), (1, 97, 768), (1, 179, 1600), (1, 289, 3520), (1, 511, 5504),
    (2, 41, 224), (2, 95, 672), (2, 157, 1984), (2, 267, 4064), (2, 501, 7104),
    (4, 51, 544), (4, 123, 1408), (4, 159, 2592), (4, 297, 4384), (4, 413, 7360),
    (8, 39, 480), (8, 95, 1152), (8, 177, 2464), (8, 277, 4096), (8, 99, 6464), (8, 55, 8448),
)


def collect(cases, out, *, forecast_id=None):
    import torch
    from benchmarks.flashinfer.mla_chunk import Operator
    from benchmarks.flashinfer.mla_prefill import environment
    from harness.collect.mla_worker_decode import kernel_timings
    from harness.validation.dsa_resource import require_b200

    meta = require_b200()
    rows = []
    with environment() as cfg:
        for b, q, p, workspace in cases:
            torch.manual_seed(9371 + b + q + p)
            op = Operator(cfg, (b, 128, p, q), workspace=workspace, page_size=32)
            reference = op.verify()
            stages = kernel_timings(op.forward, launch_details=True)
            writer = kernel_timings(op.update, launch_details=True)
            row = dict(batch=b, query=q, past=p, workspace=workspace, chunks=op.plan(),
                       reference_max_abs=reference, stages=stages, writer=writer)
            rows.append(row)
            print(b, q, p, workspace, len(row["chunks"]), round(sum(s["us"] for s in stages), 2), flush=True)
            del op
    doc = dict(meta, rows=rows, collector=sha(__file__))
    if forecast_id is not None:
        doc["forecast_id"] = forecast_id
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("first", "history"))
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    cases = [(b, q, p, 65536) for b, q, p in (FIRST if a.phase == "first" else HISTORY)]
    if a.phase == "history":
        cases.extend([(1, 67, 2176, 1024), (2, 109, 1920, 1024), (4, 215, 3040, 4096), (8, 75, 3104, 4096)])
    collect(cases, a.out)
