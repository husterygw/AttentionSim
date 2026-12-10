"""Lock the paired decode geometries using only archive geometry and route columns."""

from pathlib import Path
import argparse
from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from harness.suites.mla_suite import SUITE
import json


def build(path):
    import pyarrow.parquet as pq

    filters = dict(
        device="NVIDIA B200",
        framework="VLLM",
        model="deepseek-ai/DeepSeek-V3",
        kernel_source="FLASHINFER_MLA",
        mla_dtype="bfloat16",
        kv_cache_dtype="fp8",
        isl=1,
    )
    geometry = ["batch_size", "num_heads", "step"]
    rows = [
        r
        for batch in pq.ParquetFile(path).iter_batches(columns=[*geometry, *filters])
        for r in batch.to_pylist()
        if all(r[k] == v for k, v in filters.items())
    ]
    shapes = {tuple(r[c] for c in geometry) for r in rows}
    paired = json.loads((SUITE / "confirmation.json").read_text())
    if paired["id"] != digest({k: v for k, v in paired.items() if k != "id"}):
        raise ValueError("invalid paired suite")
    holdout = paired["holdout"]
    if len(holdout) != 48 or len(set(map(tuple, holdout)) & shapes) != 48:
        raise ValueError("paired holdout is missing FP8 geometry")
    doc = dict(
        source=path.name,
        source_sha256=sha(path),
        filters=filters,
        columns=geometry,
        source_rows=len(rows),
        count=len(shapes),
        geometry_id=digest(sorted(shapes)),
        bf16_suite_id=paired["id"],
        holdout=holdout,
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("--out", type=Path, default=SUITE / "fp8_decode.json")
    a = p.parse_args()
    persist(a.out, build(a.parquet))
