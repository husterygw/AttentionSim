"""Time-blind selection for the streaming-page experiment."""

import hashlib
from collections import defaultdict
from math import ceil
from harness.suites.paired_split_suite import (
    ROOT,
    read,
    geometry,
    catalog,
    DEFAULT_CATALOG,
    shape,
    runtime_profile,
)
from harness.native import persist, sha


def generate():
    used = set()
    for directory in ("suites", "experiments", "cases"):
        for case_file in (ROOT / "configs" / directory).rglob("*.json"):
            if case_file.name != "page_pipeline.json":
                used.update(geometry(read(case_file)))
    for p in (ROOT / "data/raw/b200").glob("*split*.json"):
        used.update(geometry(read(p)))
    capacity = runtime_profile()["cluster_capacity"]
    bins = defaultdict(list)
    for r in catalog(DEFAULT_CATALOG):
        if not (
            r["B200"]
            and r["phase"] == "generation"
            and r["attention_dtype"] == r["kv_dtype"] == "bfloat16"
            and r["qk_dim"] == 128
        ):
            continue
        b, h, g, q, p = sh = tuple(shape(r))
        if (
            sh in used
            or q != 1
            or not 1 < h // g <= 32
            or b * h <= 128
            or b * (p + 1) * g > 2_000_000
        ):
            continue
        w = r["window"]
        s = min(ceil(min(p + 1, (w or p + 1) + 255) / 512), 148 // (b * g))
        if s < 2 or b * g > capacity.get(str(s), 0):
            continue
        bins[s, p + 1].append(
            dict(id=r["id"], shape=list(sh), phase="generation", window=w)
        )

    def rank(r):
        return hashlib.sha256(("page-ring/" + r["id"]).encode()).digest()

    def take(pool, count):
        result = []
        for r in sorted(pool, key=rank):
            sh = tuple(r["shape"])
            if sh not in used:
                result.append(r)
                used.add(sh)
            if len(result) == count:
                return result
        raise ValueError("insufficient distinct geometries")

    pairs = []
    for k, count in [(32768, 3), (16384, 5), (8192, 6), (4096, 5), (2048, 5)]:
        for r in take(bins[4, k], count):
            g = r["shape"][0] * r["shape"][2]
            pairs.append(dict(r, budgets=[2 * g, 4 * g]))
    pool = sum(bins.values(), [])
    holdout = take([r for r in pool if r["shape"][2] == 1], 4) + take(
        [r for r in pool if r["shape"][2] != 1], 44
    )
    controls = []
    for groups in (4, 8):
        for ratio in (6, 12, 24):
            for n in (4608, 9728, 17920, 30720):
                sh = [groups // 2, ratio * 2, 2, 1, n - 1]
                if tuple(sh) in used:
                    raise ValueError("control intersects reserved geometry")
                used.add(tuple(sh))
                controls.append(
                    dict(
                        id=f"ring-control-{groups}-{ratio}-{n}",
                        shape=sh,
                        phase="generation",
                        window=0,
                        budgets=[4 * groups, 8 * groups],
                    )
                )
    return dict(
        catalog_sha256=sha(DEFAULT_CATALOG),
        holdout=holdout,
        interventions=pairs,
        controls=controls,
    )


if __name__ == "__main__":
    import sys

    persist(sys.argv[1], generate())
