"""Recollect local B200 probes into a new evidence directory."""

import os
import shutil
import subprocess
from pathlib import Path
from .inventory import inventory
from .native import collect, pack_sweep, query_sweep
from harness.collect.paged_suite import run as paged


def run(args):
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("select the B200 for collection with CUDA_VISIBLE_DEVICES")
    out = Path(args.raw)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a new raw directory for collection")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("memory.json", "tensor_bf16.json"):
        shutil.copyfile(
            Path(args.gemm) / "data/profiles/b200/v1/primitives" / name, out / name
        )
    inventory(args.build, out, args.cutlass, args.gemm)
    inventory(args.build, out, args.cutlass, args.gemm, extra=True)
    with (out / "scalar.csv").open("x") as f:
        subprocess.run([str(Path(args.build) / "primitives")], stdout=f, check=True)
    for mode in ("primitive", "stats", "common"):
        collect(args.suite, args.build, out, mode)
    pack_sweep(args.suite, args.build, out)
    query_sweep(args.suite, args.build, out)
    with (out / "stream.csv").open("x") as f:
        subprocess.run([str(Path(args.build) / "stream")], stdout=f, check=True)
    paged(args.paged_suite, out)
