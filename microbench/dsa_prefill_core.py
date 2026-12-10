"""Measure isolated sparse workers and forced mask/FA4 probes on synthetic first prompts."""

import argparse
from pathlib import Path
import numpy as np
import torch
from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa_prefill_selection import synthetic, locality
from benchmarks.vllm.dsa_prefill_core import Core, sample
from benchmarks.vllm.dsa_prefill_indexer import Case as Prompt, Runner, module
from harness.native import persist
from harness.validation.mla_eval import verified


def probes():
    for b in (1, 2, 3, 4, 8, 16, 32, 64, 128):
        cap = min(1024, 8192 // b)
        short = {2, 7, 13, 25, 51, 97, 193, 385, 705, 897, cap - 3}
        long = {2056, 2320, 2720, 3488, 3968, 4352, 5360, 6928, 7936, 8192 // b - 8}
        for n in sorted(
            {v for v in short if v <= cap} | {v for v in long if 2049 < v <= 8192 // b}
        ):
            yield b, n, "sparse_mqa"
    for b in (1, 2):
        for n in (3504, 3856, 4032):
            yield b, n, "masked_mha"


def collect(out, work):
    rows = []
    with module.runtime() as cfg:
        runner = Runner(cfg)
        for b, n, route in probes():
            path = work / f"{route}-{b}-{n}.json"
            if path.exists():
                rows.append(verified(path))
                continue
            p = Prompt(runner, b, n, 10431 + b + n)
            with p.context("eager"):
                patterns = {}
                for kind in (
                    ("ordered", "random") if route == "sparse_mqa" else ("striped",)
                ):
                    rng = np.random.default_rng(1781)
                    matrix = np.full((b, n, 2048), -1, np.int32)
                    near = 0
                    for i, table in enumerate(p.table.cpu().numpy()):
                        ids = synthetic(n, rng, kind)
                        near += locality(n, ids, table)
                        matrix[i, :, : ids.shape[1]] = ids
                    core = Core(p, probe_route=route, ids=matrix.reshape(b * n, 2048))
                    stages = {s: sample(fn) for s, fn in core.stages().items()}
                    k = min(n, 2048)
                    patterns[kind] = dict(
                        locality=near / (b * (k * (k + 1) // 2 + (n - k) * k - n)),
                        stages=stages,
                        linked=sample(core.run),
                    )
            row = dict(batch=b, length=n, route=route, patterns=patterns)
            row["id"] = digest(row)
            persist(path, row)
            rows.append(row)
            print(route, b, n, flush=True)
    doc = dict(
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        rows=rows,
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    collect(args.out, args.work)
