"""Paired native forward timings first, launch traces in a separate pass."""

import argparse
from itertools import groupby
import json
from pathlib import Path
from statistics import median
import numpy as np
import torch
import vllm
from benchmarks.flashinfer.mla import samples
from benchmarks.vllm import dsa_sparse_core as bench
from benchmarks.vllm import dsa_indexer
from attention_sim.hardware.loader import digest
from harness.collect.mla_gated import capture
from harness.collect.mla_measure import launches
from harness.native import persist, sha
from harness.suites.dsa_sparse_core import problem
from harness.validation.dsa_sparse_core import operands
from harness.validation.mla_eval import verified


def example(out):
    with dsa_indexer.environment() as cfg:
        case = dsa_indexer.Case(cfg, 1, 16384, 180018)
        with case.context():
            case.verify()
            ids = case.run().cpu().tolist()
        persist(out, problem(16, 16384, case.table.cpu().tolist(), ids))


def prepare(cfg, r):
    b, h, n = r["shape"]
    table, ids = operands(r)
    if digest(problem(h, n, table, ids)) != r["input_id"]:
        raise ValueError("selection differs from prediction lock")
    return bench.Case(cfg, h, table, ids, r["seed"])


def collect(lock, out):
    lock = verified(lock)
    rows = []
    with bench.runtime() as cfg:
        for shape, items in groupby(lock["rows"], key=lambda r: r["shape"]):
            items = list(items)
            cases = [prepare(cfg, r) for r in items]
            records = []
            for r, c in zip(items, cases, strict=True):
                records.append(
                    dict(
                        input_id=r["input_id"],
                        backend=c.backend,
                        max_abs=c.verify(),
                        round_us=[],
                        samples_us=dict(core=[], gather=[]),
                    )
                )
            # Deterministic shuffled visits per round; compare within-round medians.
            rng = np.random.default_rng(2491)
            for _ in range(5):
                for i in rng.permutation(len(cases)):
                    c, a = cases[i], records[i]
                    core = samples(c.run)
                    a["round_us"].append(median(core))
                    a["samples_us"]["core"].extend(core)
                    a["samples_us"]["gather"].extend(samples(c.gather))
            rows.extend(records)
            del cases
            print(shape, "timed", flush=True)
        for r, a in zip(lock["rows"], rows, strict=True):
            c = prepare(cfg, r)
            full = capture(c.run)
            trace = launches(full.replay)
            names = [s["name"].lower() for s in trace]
            if not any("remap" in s or "convert" in s for s in names):
                raise ValueError(("mapping missing from core", names))
            if not any(
                (
                    "fmha" in s
                    if c.backend == "FLASHINFER_MLA_SPARSE"
                    else ("mla" in s or "sparse" in s)
                )
                for s in names
                if "convert" not in s and "remap" not in s
            ):
                raise ValueError(("unexpected attention kernel", names))
            a["kernels"] = trace
    doc = dict(
        forecast_id=lock["id"],
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
        source_sha=sha(__file__),
        fixture_sha=sha(bench.__file__),
        rows=rows,
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("example").add_argument("out", type=Path)
    a = sub.add_parser("measure")
    a.add_argument("lock", type=Path)
    a.add_argument("out", type=Path)
    args = ap.parse_args()
    if args.action == "example":
        example(args.out)
    else:
        collect(args.lock, args.out)
