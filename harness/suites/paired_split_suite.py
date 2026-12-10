"""Reserve disjoint B200 archive cases for timing and split direction."""

import hashlib
from collections import defaultdict
from math import ceil
from harness.validation.decode_io_eval import ROOT, read
from harness.native import sha, persist
from harness.suites.grouped_cluster_suite import geometry
from harness.ops_shapes import DEFAULT_CATALOG, read as catalog, shape
from attention_sim.paths.sm100 import runtime_profile


def generate():
    used = set()
    for p in list((ROOT / "configs/suites").rglob("*.json")) + list(
        (ROOT / "data/raw/b200").glob("*split*.json")
    ):
        if p.name != "paired_split_pairs.json":
            used.update(geometry(read(p)))
    capacity = runtime_profile()["cluster_capacity"]
    available = []
    for r in catalog(DEFAULT_CATALOG):
        if not (
            r["B200"]
            and r["phase"] == "generation"
            and r["kv_dtype"] == r["attention_dtype"] == "bfloat16"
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
        n = min(ceil(min(p + 1, (w or p + 1) + 255) / 512), 148 // (b * g))
        if n >= 2 and b * g <= capacity.get(str(n), 0):
            available.append(
                (n, dict(shape=list(sh), window=w, id=r["id"], phase="generation"))
            )

    def select(paired, mqa, count):
        bins = defaultdict(list)
        for split, r in available:
            b, h, g, q, p = r["shape"]
            if (
                (g == 1) != mqa
                or tuple(r["shape"]) in used
                or (paired and (split < 4 or b * g > min(capacity["2"], capacity["4"])))
            ):
                continue
            bins[
                split, h // g, ceil(min(p + 1, r["window"] or p + 1) / (256 * split))
            ].append(r)
        for cases in bins.values():
            cases.sort(
                key=lambda r: hashlib.sha256(
                    ("split-pairs/" + r["id"]).encode()
                ).digest()
            )
        out = []
        while len(out) < count:
            before = len(out)
            for key in sorted(bins):
                cases = bins[key]
                while cases and tuple(cases[-1]["shape"]) in used:
                    cases.pop()
                if cases:
                    r = cases.pop()
                    sh = r["shape"]
                    used.add(tuple(sh))
                    budgets = [s * sh[0] * sh[2] for s in [2, 4]]
                    out.append(dict(r, budgets=budgets) if paired else r)
                    if len(out) == count:
                        break
            if before == len(out):
                raise ValueError("too few distinct geometries")
        return out

    pairs = select(True, True, 2) + select(True, False, 22)
    holdout = select(False, True, 24) + select(False, False, 24)
    controls = []
    for b in [1, 2, 4, 8]:
        for n in [1537, 2048]:
            controls.append(
                dict(
                    id=f"control-{b}-{n}",
                    shape=[b, 8, 1, 1, n - 1],
                    window=0,
                    phase="generation",
                    budgets=[b * 2, b * 4],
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
