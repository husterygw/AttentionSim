"""Freeze per-stage service curves from isolated prefill CUDA kernels."""

from statistics import median

from attention_sim.hardware.loader import digest, load
from harness.validation.mla_eval import verified


def build(raw):
    data = verified(raw)
    operators = {}
    linked = {}
    for row in data["rows"]:
        for stage, samples in row["samples_us"].items():
            operators.setdefault(stage, {}).setdefault(str(row["batch"]), {})[
                str(row["length"])
            ] = median(samples)
        for mode, times in row["linked_us"].items():
            linked.setdefault(mode, {}).setdefault(str(row["batch"]), {})[
                str(row["length"])
            ] = median(times)
    doc = {
        "kind": "dsa_fp8_prefill_indexer",
        "base_id": load()["id"],
        "raw_id": data["id"],
        "operators": operators,
        "linked_us": linked,
    }
    return dict(doc, id=digest(doc))
