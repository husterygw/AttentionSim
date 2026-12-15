"""Calibrate the strided torch.cat bandwidth on native FULL operands only."""

from statistics import median

from attention_sim.hardware.loader import digest, read_profile
from harness.validation.mla_eval import verified
from harness.suites.mla_suite import ROOT
from harness.native import persist


def build():
    raw = verified(ROOT / "data/raw/b200/dsa/prefill_module_primitives.json")
    source = read_profile("dsa_prefill_module.json")
    rates = []
    for row in raw["rows"]:
        if row["mode"] == "full" and "expanded_q_concat" in row["stages_us"]:
            b, n = row["shape"]
            rates.append(b * n * 128 * 192 * 4 / median(row["stages_us"]["expanded_q_concat"]))
    doc = dict(
        base_id=source["base_id"],
        probe=raw["id"],
        strided_bytes_us=median(rates),
        overlap_fraction={k: v for k, v in source["overlap_fraction"].items() if k.startswith("full/")},
    )
    return dict(doc, id=digest(doc))


def uniform():
    # H128 FlashMLA uses one pair of CTAs per row. Estimate the first
    # 64-slot tile and the marginal cost from unsaturated isolated probes.
    from harness.calibration.dsa_sparse_core import build as sparse

    core = sparse(ROOT / "data/raw/b200/dsa/sparse_primitives.json")
    cells = core["attention_us"]["128"]

    def tile(k):
        return median(row[4] for b, values in cells.items() if int(b) <= 16 for row in values[str(k)])

    first = tile(64)
    step = (tile(2048) - first) / 31
    doc = dict(
        core_id=core["id"], decode=dict(mapping=median(core["map_us"].values()), first=first, step=step)
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    persist(ROOT / "data/profiles/b200/dsa_uniform.json", uniform())
    persist(ROOT / "data/profiles/b200/dsa_transfers.json", build())
