"""Intersect three first-prompt catalogs, using only shape and route fields."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from attention_sim.hardware.loader import digest
from harness.native import sha, persist
from harness.suites.mla_suite import SUITE

ROUTES = {
    ("FLASH_ATTN", "bfloat16", "bfloat16"): "bf16",
    ("FLASH_ATTN", "bfloat16", "fp8"): "fp8_cache",
    ("TRTLLM_RAGGED", "fp8", "fp8"): "fp8_compute",
}


def build(path):
    import pyarrow.parquet as pq

    axes = ["batch_size", "num_heads", "isl"]
    sets = defaultdict(set)
    counts = defaultdict(int)
    excluded = set()
    for chunk in pq.ParquetFile(path).iter_batches(
        columns=[
            *axes,
            "step",
            "kernel_source",
            "mla_dtype",
            "kv_cache_dtype",
            "device",
            "framework",
            "model",
        ]
    ):
        for r in chunk.to_pylist():
            if (r["device"], r["framework"], r["model"], r["step"]) != (
                "NVIDIA B200",
                "VLLM",
                "deepseek-ai/DeepSeek-V3",
                0,
            ):
                continue
            shape = tuple(r[k] for k in axes)
            if r["isl"] == 1:
                excluded.add(shape)
                continue
            key = ROUTES.get((r["kernel_source"], r["mla_dtype"], r["kv_cache_dtype"]))
            if key:
                sets[key].add(shape)
                counts[key] += 1
    shared = set.intersection(*(sets[k] for k in ROUTES.values()))
    paired = json.loads((SUITE / "prefill_nonsplit.json").read_text())
    if (
        paired.pop("id") != digest(paired)
        or len(set(map(tuple, paired["holdout"])) & shared) != 48
    ):
        raise ValueError("incomplete paired suite")
    doc = dict(
        source=path.name,
        source_sha256=sha(path),
        rows=dict(counts),
        unique={k: len(v) for k, v in sets.items()},
        shared=len(shared),
        geometry_id=digest(sorted(shared)),
        single_token_excluded=len(excluded),
        paired_suite_id=digest(paired),
        holdout=paired["holdout"],
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=SUITE / "prefill_precision.json")
    a = p.parse_args()
    persist(a.out, build(a.source))
