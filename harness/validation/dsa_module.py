"""Freeze shape-only forecasts, then replay the paired observed-selection comparison."""

import argparse
import base64
import csv
import gzip
from pathlib import Path
import zlib

import numpy as np
from attention_sim.hardware.loader import digest, read_profile
from attention_sim.runtime import predict
from harness.native import persist
from harness.suites.mla_suite import ROOT

RAW = ROOT / "data/raw/b200/dsa"
REPORT = ROOT / "reports/b200/dsa"


def problem(b, n):
    return dict(
        family="dsa",
        boundary="module",
        requests=[dict(id=str(i), query_tokens=1, past_tokens=n - 1) for i in range(b)],
    )


def freeze():
    with gzip.open(ROOT / "configs/suites/ops_simu.csv.gz", "rt") as f:
        catalog = {}
        for r in csv.DictReader(f):
            if (r["B200"], r["phase"], r["query"], r["window"]) == (
                "1",
                "generation",
                "1",
                "0",
            ):
                catalog.setdefault((int(r["batch"]), int(r["past"]) + 1), r["id"])
    rows = []
    # Fresh full-layer geometries after the pilot identified concurrent Q concat and ID remap.
    shapes = [
        (b, n)
        for b in (1, 2, 4, 8, 16, 32)
        for n in (64, 256, 1024, 4096, 16384, 65536)
    ]
    shapes += [
        (3, 2048),
        (6, 2048),
        (48, 2048),
        (48, 16384),
        (80, 4096),
        (96, 16384),
        (112, 8192),
        (128, 24576),
    ]
    for b, n in shapes:
        rows.append(
            dict(
                shape=[b, n],
                source=catalog.get((b, n), "supplemental"),
                seed=81781 + 17 * b + n,
                prediction=predict(problem(b, n)),
            )
        )
    doc = dict(
        rows=rows,
        explicit_profile=read_profile("dsa_decode_services.json")["id"],
        targets=dict(p50=15, p90=30),
        gpu="B200",
        selection="synthetic_uniform",
    )
    return dict(doc, id=digest(doc))


def encode_values(matrix):
    raw = np.asarray(matrix, dtype="<i4").tobytes()
    return base64.b64encode(zlib.compress(raw)).decode("ascii")


def observed_request(a):
    b, n = a["shape"]
    spec = problem(b, n)
    for field in ("selected_ids", "page_table"):
        raw = zlib.decompress(base64.b64decode(a[field], validate=True))
        matrix = np.frombuffer(raw, dtype="<i4").reshape(
            b, min(n, 2048) if field == "selected_ids" else (n + 63) // 64
        )
        for req, values in zip(spec["requests"], matrix, strict=True):
            req[field] = values.tolist()
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze",))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    persist(args.out, freeze())
