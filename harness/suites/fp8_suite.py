"""Select paired BF16/E4M3 geometries without opening latency columns."""

import hashlib
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
from harness.native import persist, sha
from harness.ops_shapes import DEFAULT_CATALOG, read, shape
from harness.suites.vllm_wave_suite import split_cases


def generate(root):
    previous = set(map(tuple, split_cases()))

    def exclude(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                exclude(v)
        elif isinstance(obj, list):
            if len(obj) == 5 and all(type(x) is int for x in obj):
                previous.add(tuple(obj))
            else:
                for v in obj:
                    exclude(v)

    for f in sorted((root / "configs/suites").glob("*.json")):
        exclude(json.loads(f.read_text()))
    exclude(
        json.loads((root / "data/raw/b200/vllm_split_changes.json").read_text())[
            "pairs"
        ]
    )
    paired = defaultdict(set)
    for r in read(DEFAULT_CATALOG):
        if r["B200"] and r["qk_dim"] == 128 and r["attention_dtype"] == "bfloat16":
            paired[r["phase"], tuple(shape(r)), r["window"]].add(r["kv_dtype"])
    groups = defaultdict(list)
    for (phase, s, w), dtypes in paired.items():
        b, h, g, q, p = s
        if (
            dtypes != {"fp8", "bfloat16"}
            or s in previous
            or (q == 1 and phase == "context")
        ):
            continue
        if (
            b * (p + q) * g > 2_000_000
            or b * q * h > 1_000_000
            or b * h * q * min(q + p, w or q + p) > 2**32
        ):
            continue
        family = "mha" if h == g else "mqa" if g == 1 else "gqa"
        key = (
            phase,
            family,
            q + p > 512,
            bool(w and w < p + q),
            (b * h * ceil(q / 256) if q > 1 else b * g) > 148,
        )
        groups[key].append(
            dict(
                id="-".join(map(str, (phase, *s, w))),
                shape=list(s),
                phase=phase,
                window=w,
            )
        )

    def rank(x):
        return hashlib.sha256(("paired-kv/" + str(x)).encode()).digest()

    for rows in groups.values():
        rows.sort(key=lambda r: rank(r["id"]))
    diag = []
    hold = []
    for phase in ("context", "generation"):
        keys = sorted((k for k in groups if k[0] == phase), key=rank)
        for family in ("mha", "gqa", "mqa"):
            for long in (False, True):
                options = [
                    r
                    for k in keys
                    if k[1:3] == (family, long)
                    for r in groups[k]
                    if tuple(r["shape"]) not in previous
                    and (
                        not long
                        or bool(r["window"] < sum(r["shape"][-2:]) and r["window"])
                        == (family == "gqa")
                    )
                ]
                r = min(options, key=lambda r: rank(r["id"]))
                diag.append(r)
                previous.add(tuple(r["shape"]))
        count = 0
        for i in range(max(len(groups[k]) for k in keys)):
            for k in keys:
                if i >= len(groups[k]):
                    continue
                r = groups[k][i]
                if tuple(r["shape"]) in previous:
                    continue
                hold.append(r)
                previous.add(tuple(r["shape"]))
                count += 1
                if count == 64:
                    break
            if count == 64:
                break
        assert count == 64
    return dict(catalog_sha256=sha(DEFAULT_CATALOG), diagnostic=diag, holdout=hold)


if __name__ == "__main__":
    import sys

    persist(sys.argv[1], generate(Path(__file__).resolve().parents[2]))
