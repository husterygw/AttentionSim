"""Build fixed K3 profiles using only standalone device microbenchmarks."""

from statistics import median
from attention_sim.hardware.loader import digest, load
from harness.validation.mla_eval import verified


def build(raw):
    operators, cute = {}, {}
    for r in verified(raw)["rows"]:
        if r["split"] != "train":
            continue
        b, h, k = map(str, r["shape"])
        if r["kind"] == "cute_core":
            cute.setdefault(h, {}).setdefault(b, {})[k] = median(r["samples"]["core"])
        else:
            route = "parallel" if int(b) < 512 else "fused"
            group = operators.setdefault(h, {}).setdefault(route, {})
            for name, samples in r["samples"].items():
                group.setdefault(name, {})[b] = median(samples)
    doc = dict(
        kind="kimi_k3_nope_bf16",
        base_id=load()["id"],
        operators=operators,
        cute_core_us=cute,
    )
    return dict(doc, id=digest(doc))
