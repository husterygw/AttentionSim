"""Import geometry only and select a deterministic holdout before timing."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

from attention_sim.hardware.loader import digest

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "configs/suites/mla"
if not SUITE.is_dir():
    SUITE = Path(__file__).resolve().parents[1] / "catalog/mla"
CATALOG = "catalog.csv.gz"


def select(shapes):
    # Six cases per head count. Cycle target batch and context strata across heads.
    rows = []
    batches = [1, 4, 16, 64, 256, 1024]
    lengths = [2, 32, 256, 2048, 16384, 131072]
    for i, h in enumerate(sorted({h for _, h, _ in shapes})):
        for j, b in enumerate(batches):
            k = lengths[(i + j) % len(lengths)]
            candidates = [
                x
                for x in shapes
                if x[1] == h and x not in rows and x[0] * max(x[2], 64) <= 2**20
            ]

            def distance(x):
                db = abs(b.bit_length() - x[0].bit_length())
                dk = abs(k.bit_length() - x[2].bit_length())
                return db + dk, dk, x

            rows.append(min(candidates, key=distance))
    return [list(s) for s in rows]


def build(path, out):
    import pyarrow.parquet as pq

    fields = [
        "device",
        "framework",
        "kernel_source",
        "model",
        "mla_dtype",
        "kv_cache_dtype",
        "num_heads",
        "batch_size",
        "step",
        "isl",
    ]
    table = pq.read_table(path, columns=fields)
    rows = [
        r
        for r in table.to_pylist()
        if r["device"] == "NVIDIA B200"
        and r["framework"] == "VLLM"
        and r["kernel_source"] == "FLASHINFER_MLA"
        and r["model"] == "deepseek-ai/DeepSeek-V3"
        and r["mla_dtype"] == r["kv_cache_dtype"] == "bfloat16"
    ]
    if not rows or any(r["isl"] != 1 for r in rows):
        raise ValueError("expected single-token decode dataset")
    shapes = sorted({(r["batch_size"], r["num_heads"], r["step"]) for r in rows})
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["batch", "heads", "kv_tokens"])
    writer.writerows(shapes)
    out.mkdir(parents=True, exist_ok=True)
    data = buf.getvalue().encode()
    (out / CATALOG).write_bytes(gzip.compress(data, mtime=0))
    manifest = dict(
        source=path.name,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        catalog_content_sha256=hashlib.sha256(data).hexdigest(),
        source_rows=len(rows),
        count=len(shapes),
        columns=["batch", "heads", "kv_tokens"],
        holdout=select(shapes),
    )
    manifest["id"] = digest(manifest)
    (out / "suite.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("--out", type=Path, default=SUITE)
    a = p.parse_args()
    build(a.parquet, a.out)
