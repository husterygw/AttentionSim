"""Select geometry-disjoint B200 cases without reading latency columns."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from harness.ops_shapes import read, DEFAULT_CATALOG, shape
from harness.native import sha


def generate(root, archive):
    import pyarrow.parquet as pq

    suites = root / "configs/suites"
    diag = [
        r
        for fname in ("ops_b200", "ops_b200_limits")
        for r in json.loads((suites / (fname + ".json")).read_text())["cases"]
    ]
    excluded = {tuple(r["shape"]) for r in diag}
    for name in ("b200", "confirmation", "final", "cache", "split"):
        obj = json.loads((suites / (name + ".json")).read_text())
        for field in ("fixed_holdout", "backend_holdout", "shapes"):
            excluded.update(tuple(s) for s in obj.get(field, []))
    lookup = {}
    sources = {}
    for phase in ("context", "generation"):
        path = archive / (phase + "_attention_perf.parquet")
        sources[phase] = sha(path)
        for r in pq.read_table(
            path,
            columns=[
                "isl",
                "step",
                "batch_size",
                "num_heads",
                "num_key_value_heads",
                "window_size",
                "head_dim",
                "kv_cache_dtype",
                "attn_dtype",
                "kernel_source",
            ],
        ).to_pylist():
            if (
                r["head_dim"] == 128
                and r["kv_cache_dtype"] == r["attn_dtype"] == "bfloat16"
            ):
                lookup[
                    (
                        phase,
                        r["batch_size"],
                        r["num_heads"],
                        r["num_key_value_heads"],
                        r["isl"],
                        r["step"],
                        r["window_size"],
                    )
                ] = r["kernel_source"]

    def record(r):
        return dict(
            id=r["id"],
            shape=r["shape"],
            window=r["window"],
            phase=r["phase"],
            archive_backend=lookup[(r["phase"], *r["shape"], r["window"])],
        )

    bins = defaultdict(list)
    for row in read(DEFAULT_CATALOG):
        if not row["B200"] or row["qk_dim"] != 128 or row["kv_dtype"] != "bfloat16":
            continue
        b, h, g, q, p = shape(row)
        if (b, h, g, q, p) in excluded or (q == 1 and row["phase"] == "context"):
            continue
        if (
            b * (q + p) * g > 2_000_000
            or b * q * h > 1_000_000
            or b * h * q * min(p + q, row["window"] or (p + q)) > 2**32
        ):
            continue
        phase = row["phase"]
        length = q if phase == "context" else p + 1
        key = (
            phase,
            "mha" if h == g else "mqa" if g == 1 else "gqa",
            b > 1,
            min(
                3,
                sum(
                    length > x
                    for x in (
                        (64, 512, 2048) if phase == "context" else (16, 1024, 8192)
                    )
                ),
            ),
            bool(row["window"]),
        )
        bins[key].append(record(dict(row, shape=shape(row))))
    held = []
    for phase in ("context", "generation"):
        groups = [
            sorted(
                group,
                key=lambda r: hashlib.sha256(
                    ("local-vllm-1/" + r["id"]).encode()
                ).digest(),
            )
            for k, group in sorted(bins.items())
            if k[0] == phase
        ]
        # Interleave strata, retaining at least one case for every nonempty cell.
        choices = [
            g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)
        ]
        held.extend(choices[:48])
    assert len(held) == 96
    return dict(source_sha256=sources, diagnostic=list(map(record, diag)), holdout=held)


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[2]
    out = generate(root, Path(sys.argv[1]))
    (root / "configs/suites/vllm_b200.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
