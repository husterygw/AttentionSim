"""V4 worker context from isolated output stages versus their resident leaves."""

from statistics import median
from attention_sim.hardware.loader import digest, read_profile
from attention_sim.microarch.projections import worker_profile
from attention_sim.paths.deepseek_v4 import worker_module as worker
from harness.calibration.delta_module import ROOT
from harness.native import persist
from gemm_sim.io import read


def build():
    root = ROOT / "data/raw/b200/resource/v4_worker_module"
    probe, stages = (read(root / f"{name}.json") for name in ("probe", "stages"))
    base = read_profile("v4_worker_module.json")
    gemm = worker_profile()
    if (probe["id"], stages["id"]) != (base["probe_id"], base["stage_probe_id"]):
        raise ValueError("invalid worker probes")
    leaves = {
        r["graph_batch"]: r["leaves"]
        for r in probe["rows"]
        if r["committed_cache_records"] == r["graph_batch"]
    }
    keys = ("inverse_rope", "grouped_projection", "output_projection")
    extras = []
    for row in stages["rows"]:
        m = row["graph_batch"]
        if m in leaves and row["variant"] == "swa":
            resident = sum(k["us"] for name in keys for k in leaves[m][name])
            extras.append(row["stages_us"]["output"] - resident)
    if len(extras) < 3:
        raise ValueError("missing paired stage probes")
    volume = worker.GROUPS * worker.GROUP_K * worker.GROUP_N + 4096 * 8192
    fraction = median(extras) * gemm["parameters"]["hbm_peak"] / volume
    body = dict(
        base_id=base["base_id"],
        sources=[probe["id"], stages["id"]],
        dependencies={k: base["dependencies"][k] for k in ("decode", "csa", "indexer", "compression")},
        gemm_id=gemm["id"],
        capture_sizes=base["capture_sizes"],
        verified_variants=base["verified_variants"],
        services=dict(refill_fraction=max(0.0, min(1.0, fraction))),
    )
    return dict(body, id=digest(body))


if __name__ == "__main__":
    persist(ROOT / "data/profiles/b200" / worker.PROFILE, build())
