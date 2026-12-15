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
            operators.setdefault(stage, {}).setdefault(str(row["batch"]), {})[str(row["length"])] = median(
                samples
            )
        for mode, times in row["linked_us"].items():
            linked.setdefault(mode, {}).setdefault(str(row["batch"]), {})[str(row["length"])] = median(
                times
            )
    doc = {
        "kind": "dsa_fp8_prefill_indexer",
        "base_id": load()["id"],
        "raw_id": data["id"],
        "operators": operators,
        "linked_us": linked,
    }
    return dict(doc, id=digest(doc))


def compact(raw):
    from harness.calibration.worker_mla_expanded import fit
    from attention_sim.paths.dsa.prefill_indexer import work, stages

    data = verified(raw)
    hw = load()
    sm = hw["sm"]
    inputs = [(r, work(r["batch"], r["length"], sm)) for r in data["rows"]]
    services = {
        s: fit([(w[s], median(r["samples_us"][s])) for r, w in inputs]) for s in ("gather", "scan", "topk")
    }
    doc = dict(kind="dsa_index_stages", services=services, base_id=hw["id"], probe=data["id"])
    # Only isolated indexer runs. Measure the extra launch gaps on eager.
    doc["dispatch_us"] = {
        "full": 0.0,
        "eager": median(
            median(r["linked_us"]["eager"]) - sum(stages(doc, r["batch"], r["length"], sm).values())
            for r, _ in inputs
        ),
    }
    return dict(doc, id=digest(doc))
