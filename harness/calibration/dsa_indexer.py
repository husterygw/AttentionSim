"""Freeze independent dot/reduction and Top-K service curves by physical route."""

from collections import defaultdict
from math import ceil
from statistics import median
from attention_sim.hardware.loader import digest, load
from harness.calibration.mla_projected import anchors
from harness.validation.mla_eval import verified


def build(path):
    raw = verified(path)
    scans = defaultdict(lambda: defaultdict(list))
    selects = {}
    for r in raw["rows"]:
        n, b = r["length"], r["batch"]
        scans[b][ceil(n / 64)].append(median(r["scan_us"]))
        group = selects.setdefault(r["topk_backend"], {}).setdefault(
            "all" if n <= 2048 else "select", {}
        )
        group.setdefault(str(b), {})[n] = median(r["topk_us"])
    scan = {
        str(b): anchors({x: median(v) for x, v in by_page.items()})
        for b, by_page in scans.items()
    }
    for modes in selects.values():
        for group in modes.values():
            for b, points in group.items():
                group[b] = anchors(points)
    doc = dict(
        kind="dsa_fp8_indexer",
        base_id=load()["id"],
        raw_id=raw["id"],
        scan_page_us=scan,
        topk_us=selects,
    )
    return dict(doc, id=digest(doc))
