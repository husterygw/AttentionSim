"""Capture warm fused attention counters for fixed AB18 interventions via Nsight Compute."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

from attention_sim.hardware.loader import digest
from harness.native import persist

SHAPE = (16, 128, 16384)
VARIANTS = ("recent", "cluster", "random", "shuffled", "remapped")


def kernel(shape):
    import torch
    from benchmarks.vllm.dsa_sparse_core import Case, runtime
    from harness.validation.dsa_sparse_core import operands

    b, h, n = shape
    with runtime() as cfg:
        for variant in VARIANTS:
            r = dict(shape=shape, variant=variant, seed=73911 + b + n)
            table, ids = operands(r)
            c = Case(cfg, h, table, ids, r["seed"])
            for _ in range(8):
                c.fused()
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range("ab18_" + variant):
                c.fused()
            torch.cuda.synchronize()


def collect(out, ncu, capacity):
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "counters.csv"
        metrics = ["dram__bytes_read.sum", "lts__t_sectors_op_read.sum"]
        args = [
            ncu,
            "--csv",
            "--page",
            "raw",
            "--print-units",
            "base",
            "--clock-control",
            "none",
            "--cache-control",
            "none",
            "--metrics",
            ",".join(metrics),
            "--nvtx",
            "--print-nvtx-rename",
            "kernel",
        ]
        for variant in VARIANTS:
            args += ["--nvtx-include", "ab18_" + variant + "/"]
        subprocess.run(
            args
            + [
                "--log-file",
                str(file),
                sys.executable,
                "-m",
                __name__
                if __name__ != "__main__"
                else "microbench.dsa_sparse_counters",
                "kernel",
            ]
            + (["--capacity"] if capacity else []),
            check=True,
        )
        with file.open() as f:
            data = list(csv.DictReader(line for line in f if line.startswith('"')))
        rows = []
        for variant in VARIANTS:
            group = [
                r
                for r in data
                if any(
                    "ab18_" + variant in str(r[c])
                    for c in r
                    if c == "Kernel Name" or "Push/Pop" in c
                )
            ]
            if not group:
                raise RuntimeError(f"no Nsight Compute records for {variant}")
            rows.append(
                dict(
                    variant=variant,
                    kernels=len(group),
                    **{
                        m: sum(float(r[m].replace(",", "")) for r in group)
                        for m in metrics
                    },
                )
            )
    doc = dict(
        shape=[128, 128, 16384] if capacity else list(SHAPE),
        rows=rows,
        cache_control="none",
        clock_control="none",
        warmups=8,
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("kernel", "collect"))
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--ncu", default="ncu")
    ap.add_argument("--capacity", action="store_true")
    a = ap.parse_args()
    if a.action == "kernel":
        kernel((128, 128, 16384) if a.capacity else SHAPE)
    else:
        collect(a.out, a.ncu, a.capacity)
