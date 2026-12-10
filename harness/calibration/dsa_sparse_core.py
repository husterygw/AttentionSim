"""Calibrate mapping, gather and fused workers using isolated timings only."""

from collections import defaultdict
from statistics import median
from attention_sim.hardware.loader import digest, load
from harness.validation.mla_eval import verified


def build(path):
    raw = verified(path)
    groups = defaultdict(lambda: defaultdict(list))
    maps = defaultdict(list)
    backends = {}
    for r in raw["rows"]:
        b, h, k = r["b"], r["h"], r["k"]
        backend = backends.setdefault(str(h), r["backend"])
        if backend != r["backend"]:
            raise ValueError("backend changed within head-count group")
        coord = tuple(round(x, 4) for x in r["features"])
        times = r["samples_us"]
        groups[str(h), str(b), str(k)][coord].append(median(times["fused"]))
        if "gather" in times:
            groups["gather", str(b), str(k)][coord].append(median(times["gather"]))
            maps[str(b)].append(median(times["mapping"]))
    grid = {}
    for (stage, b, k), features in groups.items():
        grid.setdefault(stage, {}).setdefault(b, {})[k] = [
            list(coord) + [median(values)] for coord, values in features.items()
        ]
    gather = grid.pop("gather")
    doc = dict(
        kind="bf16_sparse_core",
        base_id=load()["id"],
        raw_id=raw["id"],
        backends=backends,
        map_us={k: median(v) for k, v in maps.items()},
        gather_us=gather,
        attention_us=grid,
    )
    return dict(doc, id=digest(doc))
