"""Deterministic boundary experiments and an archive-only geometry holdout."""

import hashlib
import json
from collections import defaultdict
from math import ceil
from pathlib import Path

from harness.native import persist, sha
from harness.ops_shapes import DEFAULT_CATALOG, read, shape


def controls():
    rows = []
    for b in (32, 147, 148, 149, 192, 295, 296, 297):
        for window in (0, 8192, 128):
            rows.append(dict(shape=[b, 1, 1, 256, 0], phase="context", window=window))
    for b in (8, 148, 149):
        for k in (255, 256, 257, 511, 512, 513, 1024, 2048, 4096):
            rows.append(
                dict(shape=[b, 4, 1, 1, k - 1], phase="generation", window=0, budget=1)
            )
    for i, r in enumerate(rows):
        r["id"] = f"control-{i}"
    return rows


def split_cases():
    for b, h, g in (
        (1, 16, 1),
        (1, 32, 4),
        (2, 32, 4),
        (4, 32, 8),
        (2, 16, 2),
        (4, 16, 2),
        (8, 32, 4),
        (1, 8, 1),
    ):
        for k in (8192, 16384, 32768, 65536):
            yield [b, h, g, 1, k - 1]


def generate(root, archive):
    import pyarrow.parquet as pq

    files = root / "configs/suites"
    blocked = {tuple(r["shape"]) for r in controls()} | set(map(tuple, split_cases()))

    def exclude(obj):
        if isinstance(obj, list):
            if len(obj) == 5 and all(type(n) is int for n in obj):
                blocked.add(tuple(obj))
            else:
                for child in obj:
                    exclude(child)
        elif isinstance(obj, dict):
            for child in obj.values():
                exclude(child)

    for f in sorted(files.glob("*.json")):
        if f.name != "vllm_waves.json":
            exclude(json.loads(f.read_text()))
    exclude(
        json.loads((root / "data/raw/b200/vllm_split_changes.json").read_text())[
            "pairs"
        ]
    )
    source = {}
    backends = {}
    for phase in ("context", "generation"):
        f = archive / (phase + "_attention_perf.parquet")
        source[phase] = sha(f)
        cols = [
            "batch_size",
            "num_heads",
            "num_key_value_heads",
            "isl",
            "step",
            "window_size",
            "head_dim",
            "attn_dtype",
            "kv_cache_dtype",
            "kernel_source",
        ]
        for row in pq.read_table(f, columns=cols).to_pylist():
            if (
                row["head_dim"] == 128
                and row["kv_cache_dtype"] == row["attn_dtype"] == "bfloat16"
            ):
                backends[(phase, *[row[c] for c in cols[:6]])] = row["kernel_source"]
    bins = defaultdict(list)
    for r in read(DEFAULT_CATALOG):
        b, h, g, q, p = shape(r)
        w = r["window"]
        phase = r["phase"]
        key = (phase, b, h, g, q, p, w)
        if (
            key not in backends
            or not r["B200"]
            or r["qk_dim"] != 128
            or r["attention_dtype"] != r["kv_dtype"]
            or r["kv_dtype"] != "bfloat16"
            or (b, h, g, q, p) in blocked
            or (q == 1 and phase == "context")
        ):
            continue
        if (
            b * (q + p) * g > 2_000_000
            or b * q * h > 1_000_000
            or b * h * q * min(q + p, w or q + p) > 2**32
        ):
            continue
        # Decode split CTAs only increase up to the available SM budget.
        blocks = b * h * ceil(q / 256) if q > 1 else b * g
        bins[
            (
                phase,
                "mha" if h == g else "mqa" if g == 1 else "gqa",
                blocks > 148,
                bool(w and w < q + p),
                sum(q + p > x for x in (128, 512, 2048)),
            )
        ].append(
            dict(
                id=r["id"],
                shape=shape(r),
                phase=phase,
                window=w,
                archive_backend=backends[key],
            )
        )
    held = []
    for phase in ("context", "generation"):
        groups = [
            sorted(
                group,
                key=lambda r: hashlib.sha256(("waves/" + r["id"]).encode()).digest(),
            )
            for key, group in sorted(bins.items())
            if key[0] == phase
        ]
        taken = 0
        for i in range(max(map(len, groups))):
            for group in groups:
                if i >= len(group):
                    continue
                r = group[i]
                if tuple(r["shape"]) in blocked:
                    continue
                held.append(r)
                blocked.add(tuple(r["shape"]))
                taken += 1
                if taken == 64:
                    break
            if taken == 64:
                break
        assert taken == 64
    return dict(source_sha256=source, diagnostic=controls(), holdout=held)


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[2]
    persist(sys.argv[2], generate(root, Path(sys.argv[1])))
