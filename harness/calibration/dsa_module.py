"""Freeze per-batch DSA services from detached microbenchmarks."""

from statistics import median
from attention_sim.hardware.loader import digest, load
from harness.validation.mla_eval import verified


def build(path):
    raw = verified(path)
    ops = {}
    for r in raw["rows"]:
        for name, samples in r["samples_us"].items():
            ops.setdefault(name, {})[str(r["batch"])] = median(samples)
    doc = dict(
        kind="deepseek_v32_bf16_module",
        raw_id=raw["id"],
        base_id=load()["id"],
        operators=ops,
    )
    return dict(doc, id=digest(doc))
