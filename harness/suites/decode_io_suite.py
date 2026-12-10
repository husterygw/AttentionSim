"""Choose disjoint BF16 cluster decode cases from the timing-free archive."""

import hashlib
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
from harness.suites.grouped_cluster_suite import geometry
from harness.native import persist, sha
from harness.ops_shapes import DEFAULT_CATALOG, read, shape
from attention_sim.paths.sm100 import runtime_profile
from attention_sim.hardware.loader import load


def generate(root):
    blocked = set()
    for file in (root / "configs/suites").rglob("*.json"):
        if file.name != "decode_io.json":
            blocked.update(geometry(json.loads(file.read_text())))
    for file in (root / "data/raw/b200").glob("*split*.json"):
        blocked.update(geometry(json.loads(file.read_text())))
    base = load()
    capacity = runtime_profile()["cluster_capacity"]
    bins = defaultdict(list)
    for row in read(DEFAULT_CATALOG):
        if not (
            row["B200"]
            and row["phase"] == "generation"
            and row["kv_dtype"] == "bfloat16"
            and row["attention_dtype"] == "bfloat16"
            and row["qk_dim"] == 128
        ):
            continue
        b, h, g, q, p = sh = tuple(shape(row))
        if (
            sh in blocked
            or q != 1
            or not 1 < h // g <= 32
            or b * h <= 128
            or b * (p + 1) * g > 2_000_000
        ):
            continue
        w = row["window"]
        span = min(p + 1, w or p + 1)
        pad = min(p + 1, span + 255) if w else span
        s = min(ceil(pad / 512), max(1, base["sm"] // (b * g)))
        if s < 2 or b * g > capacity.get(str(s), 0):
            continue
        tiles = ceil(ceil(pad / 256) / s)
        bins[g == 1, s, tiles, span * b * g * 512 <= base["l2"]].append(
            dict(shape=list(sh), window=w, id=row["id"], phase="generation")
        )
    rank = lambda obj: hashlib.sha256(("decode-io/" + obj["id"]).encode()).digest()
    selected = []
    for mqa in (True, False):
        strata = [
            sorted(cases, key=rank)
            for key, cases in sorted(bins.items())
            if key[0] == mqa
        ]
        count = 0
        while count < 24:
            before = count
            for cases in strata:
                while cases and tuple(cases[-1]["shape"]) in blocked:
                    cases.pop()
                if cases:
                    case = cases.pop()
                    blocked.add(tuple(case["shape"]))
                    selected.append(case)
                    count += 1
                    if count == 24:
                        break
            if before == count:
                raise ValueError("insufficient new geometries")
    return dict(catalog_sha256=sha(DEFAULT_CATALOG), holdout=selected)


if __name__ == "__main__":
    import sys

    persist(sys.argv[1], generate(Path(__file__).resolve().parents[2]))
