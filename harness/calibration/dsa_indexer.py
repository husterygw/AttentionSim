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
        group = selects.setdefault(r["topk_backend"], {}).setdefault("all" if n <= 2048 else "select", {})
        group.setdefault(str(b), {})[n] = median(r["topk_us"])
    scan = {str(b): anchors({x: median(v) for x, v in by_page.items()}) for b, by_page in scans.items()}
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


def compact(path):
    from attention_sim.paths.dsa.indexer import quantities
    from harness.calibration.worker_mla_expanded import fit

    hw = load()
    data = verified(path)
    groups = defaultdict(list)
    for r in data["rows"]:
        route, kernel, tier, x, y = quantities(r["batch"], r["length"], hw)
        if route != r["topk_backend"]:
            raise ValueError("unknown native Top-K route")
        groups[tier].append((x, median(r["scan_us"])))
        groups[kernel].append((y, median(r["topk_us"])))
    doc = dict(base_id=hw["id"], probe=data["id"], rates={k: fit(v) for k, v in groups.items()})
    return dict(doc, id=digest(doc))
