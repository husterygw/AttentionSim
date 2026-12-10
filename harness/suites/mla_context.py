"""Extract first-prefill geometry and lock a stratified B200 confirmation suite."""

import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from harness.suites.mla_suite import SUITE


def build(path, out):
    import pyarrow.parquet as pq

    keys = [
        "device",
        "model",
        "framework",
        "mla_dtype",
        "kv_cache_dtype",
        "step",
        "kernel_source",
        "batch_size",
        "num_heads",
        "isl",
    ]
    rows = [
        r
        for r in pq.read_table(path, columns=keys).to_pylist()
        if r["model"] == "deepseek-ai/DeepSeek-V3"
        and r["device"] == "NVIDIA B200"
        and r["framework"] == "VLLM"
        and r["mla_dtype"] == r["kv_cache_dtype"] == "bfloat16"
    ]
    if not rows or any(r["step"] != 0 for r in rows):
        raise ValueError("expected first context without history")
    archive = sorted(
        {(r["batch_size"], r["num_heads"], r["isl"], r["kernel_source"]) for r in rows}
    )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["batch", "heads", "prompt_tokens", "archive_kernel_source"])
    writer.writerows(archive)
    data = buf.getvalue().encode()
    selected = []
    for h in (1, 2, 4, 8, 16, 32, 64, 128):
        for low, high in ((2, 128), (129, 2048), (2049, 32768)):
            choices = [
                (b, h, q)
                for b, hh, q, _ in archive
                if hh == h
                and low <= q <= high
                and b * h * q <= 2**21
                and b * h * q * q <= 2**38
            ]
            choices.sort(
                key=lambda s: hashlib.sha256(
                    f"expanded-core-B200/{s}".encode()
                ).digest()
            )
            first = choices[0]
            selected.extend(
                (
                    first,
                    next(s for s in choices if s[0] != first[0] and s[2] != first[2]),
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "context.csv.gz").open("xb") as f:
        f.write(gzip.compress(data, mtime=0))
    doc = dict(
        source=path.name,
        source_sha256=sha(path),
        catalog_content_sha256=hashlib.sha256(data).hexdigest(),
        records=len(rows),
        unique_shapes=len(archive),
        single_token=sum(r[2] == 1 for r in archive),
        holdout=[list(s) for s in selected],
    )
    doc["id"] = digest(doc)
    persist(out / "prefill_suite.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("--out", type=Path, default=SUITE)
    a = p.parse_args()
    build(a.parquet, a.out)
