"""BF16 expanded MLA uses the same 512 x (128*256) linear for all segments."""

from collections import defaultdict
from statistics import median

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.hardware.resource import load_resource
from attention_sim.paths.mla import worker_expanded as model
from harness.calibration.delta_module import ROOT
from harness.calibration.worker_mla_expanded import match, label, fit
from harness.native import persist
from harness.validation.mla_eval import verified


def build():
    hw = load_resource()
    src = model.load_worker_profile(hw)
    rates = read_profile("v41_resources.json")
    tensor = rates["parameters"]["rates"]["bf16"]
    root = ROOT / "data/raw/b200/resource/worker_mla_expanded"
    first, history = (verified(root / f"{name}_probe.json") for name in ("first", "history"))
    small, timings = [], defaultdict(list)
    for probe in (first, history):
        for row in probe["rows"]:
            case = model.Prefill(row["batch"], row["query"], row["past"], row["workspace"], "forward_mha")
            stages, chunks = model.recipe(case, hw, src["gemm_grid"])
            if chunks != row["chunks"]:
                raise ValueError("unexpected MLA history segmentation")
            for stage, kernels in match(stages, label(row["stages"], len(chunks))):
                us = sum(k["us"] for k in kernels)
                if stage["kind"] == "projection" and stage["gemm_m"] <= 128 and probe is first:
                    small.append(us)
                elif stage["kind"] == "attention":
                    # Same FA4 tile service. Masking changes the issued work.
                    key = "fa4_" + str(stage["geometry"]["q_tile"])
                    timings[key].append((stage["features"], us))
    doc = dict(
        source=src["id"],
        probe=first["id"],
        history=history["id"],
        rates=rates["id"],
        attention={k: fit(v) for k, v in timings.items()},
        services=dict(first_us=median(small), bf16=tensor),
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    persist(ROOT / "data/profiles/b200/mla_projection.json", build())
