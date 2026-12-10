"""Collect cluster page transfers; NumPy/Python scoring is entirely CPU-side."""

import csv
import gzip
import io
import json
import os
from pathlib import Path
import random
import subprocess
from collections import defaultdict
from statistics import median
from harness.native import sha, persist
from attention_sim.microarch.grouped_merge import load as merge_profile
from attention_sim.hardware.loader import digest

GROUPS = {2: [8, 16, 32, 64], 4: [8, 16, 32], 8: [8, 16]}
TRAIN = (256, 512, 1024, 2048, 4096, 8192)
TEST = (255, 257, 768, 1536, 3072, 6144)


def cells():
    rows = []
    resources = merge_profile()["resources"]["bf16"]
    for splits, axis in GROUPS.items():
        for groups in axis:
            for tile in (8, 16, 32):
                smem = int(resources[str(tile)].split("x")[1])
                # Fit with MQA; hold out native multi-head page strides as well as lengths.
                rows.extend((groups, 1, tile, splits, n, 0, smem) for n in TRAIN)
                rows.extend((groups, 4, tile, splits, n, 0, smem) for n in TEST)
                # Repeated-address vs disjoint-bank controls at identical concurrency.
                rows.extend(
                    (groups, 1, tile, splits, n, 1, smem) for n in (256, 1024, 4096)
                )
    random.Random(149).shuffle(rows)
    return rows


def collect(binary, output):
    output = Path(output)
    rows = cells()
    args = "".join(" ".join(map(str, r)) + "\n" for r in rows)
    result = subprocess.run(
        [binary], input=args, text=True, capture_output=True, check=True
    )
    parsed = list(csv.DictReader(io.StringIO(result.stdout)))
    if len(parsed) != 7 * len(rows):
        raise ValueError("incomplete measurements")
    with gzip.open(output, "xt") as f:
        f.write(result.stdout)
    persist(
        str(output) + ".json",
        dict(
            device=os.environ["CUDA_VISIBLE_DEVICES"],
            binary_sha256=sha(binary),
            source_sha256=sha(
                Path(__file__).resolve().parents[2] / "microbench/cuda/kv/decode_io.cu"
            ),
            raw_sha256=sha(output),
            cells=len(rows),
            repeats=7,
            hardware=subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    os.environ["CUDA_VISIBLE_DEVICES"],
                    "--query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip(),
        ),
    )


def summarize(raw):
    with gzip.open(raw, "rt") as f:
        cells = defaultdict(list)
        for row in csv.DictReader(f):
            key = tuple(
                int(row[k])
                for k in ("groups", "kvheads", "heads", "splits", "tokens", "rotate")
            )
            cells[key].append(
                {
                    k: float(row[k])
                    for k in ("empty", "setup", "read", "joint", "serial")
                }
            )
    return cells


def key(groups, heads, splits):
    return f"{groups}/{heads}/{splits}"


def build(raw, out, *, waves_path=None):
    import numpy as np
    from attention_sim.microarch.service_curve import curve
    from attention_sim.paths.sm100 import runtime_profile

    raw = Path(raw)
    meta = json.loads(Path(str(raw) + ".json").read_text())
    if sha(raw) != meta["raw_sha256"]:
        raise ValueError("probe provenance mismatch")
    samples = summarize(raw)
    tables = {}
    for splits, axis in GROUPS.items():
        for g in axis:
            for h in (8, 16, 32):
                rows = samples[g, 1, h, splits, 256, 0]
                base = median(r["empty"] for r in rows)
                overlap = [
                    r["setup"] + r["read"] - r["joint"] - r["empty"] for r in rows
                ]
                serial = [r["serial"] - r["joint"] for r in rows]
                # Require both paired contrasts to be positive in at least 6/7 repeats.
                shared = 0
                if min(sorted(overlap)[1], sorted(serial)[1]) > 0:
                    shared = max(
                        0,
                        min(
                            median(overlap),
                            median(serial),
                            median(r["setup"] for r in rows) - base,
                        ),
                    )
                service = {
                    str(n): max(
                        0,
                        median(r["read"] for r in samples[g, 1, h, splits, n, 0])
                        - base,
                    )
                    for n in TRAIN
                }
                errors = []
                for n in TEST:
                    rows = samples[g, 4, h, splits, n, 0]
                    actual = median(r["read"] for r in rows) - base
                    errors.append(abs(curve(service, n) / actual - 1) * 100)
                p50, p90 = map(float, np.percentile(errors, [50, 90]))
                tables[key(g, h, splits)] = dict(
                    read_us=service,
                    overlap_us=shared,
                    test_p50=p50,
                    test_p90=p90,
                    eligible=p50 <= 15 and p90 <= 30,
                )
    p = dict(
        cells=tables,
        raw_sha256=sha(raw),
        metadata_sha256=sha(str(raw) + ".json"),
        waves_id=runtime_profile(waves_path)["id"],
    )
    persist(out, dict(**p, id=digest(p)))


if __name__ == "__main__":
    import sys

    {"collect": collect, "build": build}[sys.argv[1]](*sys.argv[2:])
