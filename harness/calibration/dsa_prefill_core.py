"""Freeze first-prompt DSA mapping, sparse FlashMLA, mask and FA4 service curves."""

from statistics import median
from attention_sim.hardware.loader import digest, load
from harness.validation.mla_eval import verified


def build(raw):
    raw = verified(raw)
    workers = {}
    for r in raw["rows"]:
        b, n = r["batch"], r["length"]
        route = r["route"]
        grid = workers.setdefault(
            "masked" if route == "masked_mha" else ("short" if n <= 1024 else "long"),
            {},
        )
        for pattern, p in r["patterns"].items():
            metrics = grid.setdefault(pattern, {})
            times = {key: median(samples) for key, samples in p["stages"].items()}
            for key, value in dict(
                times, linked=median(p["linked"]), locality=p["locality"]
            ).items():
                metrics.setdefault(key, {}).setdefault(str(b), {})[str(n)] = value
    doc = dict(
        kind="dsa_bf16_prefill_core",
        base_id=load()["id"],
        raw_id=raw["id"],
        workers=workers,
    )
    return dict(doc, id=digest(doc))
