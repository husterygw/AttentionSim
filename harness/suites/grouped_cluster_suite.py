"""Preselect archive holdout and same-input budget interventions using geometry only."""

import hashlib
import json
from collections import defaultdict
from math import ceil
from pathlib import Path
from harness.ops_shapes import read, shape, DEFAULT_CATALOG
from harness.native import persist, sha
from attention_sim.paths.sm100 import runtime_profile


def geometry(obj):
    if isinstance(obj, list):
        if len(obj) == 5 and all(type(i) is int for i in obj):
            yield tuple(obj)
        else:
            for value in obj:
                yield from geometry(value)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from geometry(value)


def generate(root):
    blocked = set()
    for path in list((root / "configs/suites").rglob("*.json")) + list(
        (root / "data/raw/b200").glob("*split*.json")
    ):
        if path.name not in ("grouped_suite.json", "grouped_split.json"):
            blocked.update(geometry(json.loads(path.read_text())))
    cap = runtime_profile()["cluster_capacity"]
    groups = defaultdict(list)
    for row in read(DEFAULT_CATALOG):
        if (
            not row["B200"]
            or row["phase"] != "generation"
            or row["qk_dim"] != 128
            or row["kv_dtype"] != "fp8"
            or row["attention_dtype"] != "bfloat16"
        ):
            continue
        b, h, g, q, p = sh = tuple(shape(row))
        w = row["window"]
        if (
            sh in blocked
            or h <= g
            or b * h <= 128
            or h // g > 32
            or b * (p + 1) * g > 2_000_000
        ):
            continue
        padded = min(p + 1, w + 255) if w else p + 1
        s = min(ceil(padded / 512), max(1, 148 // (b * g)))
        if s < 2 or b * g > cap.get(str(s), 0):
            continue
        case = dict(shape=list(sh), phase="generation", window=w, id=row["id"])
        groups[(g == 1, s, h // g)].append(case)
    rank = lambda case: hashlib.sha256(("grouped/" + case["id"]).encode()).digest()
    for rows in groups.values():
        rows.sort(key=rank)
    selected = []

    def take(mqa, count, intervention):
        bins = [
            (k, v)
            for k, v in sorted(groups.items(), key=lambda kv: (-kv[0][1], kv[0][2]))
            if k[0] == mqa and (not intervention or k[1] >= 4)
        ]
        cases = []
        for i in range(max(len(v) for _, v in bins)):
            for (_, s, _), v in bins:
                if i >= len(v):
                    continue
                case = v[i]
                sh = tuple(case["shape"])
                if sh in blocked:
                    continue
                blocked.add(sh)
                if intervention:
                    group = sh[0] * sh[2]
                    case = dict(case, budgets=[group * (s // 2), 148])
                cases.append(case)
                if len(cases) == count:
                    return cases
        raise ValueError("insufficient distinct archived geometries")

    for mqa in (True, False):
        selected += take(mqa, 24, False)
    interventions = take(True, 14, True) + take(False, 14, True)
    return dict(
        catalog_sha256=sha(DEFAULT_CATALOG),
        holdout=selected,
        interventions=interventions,
        diagnostic=[
            dict(
                id="original", shape=[32, 32, 1, 1, 8191], phase="generation", window=0
            )
        ],
    )


if __name__ == "__main__":
    import sys

    persist(sys.argv[1], generate(Path(__file__).resolve().parents[2]))
