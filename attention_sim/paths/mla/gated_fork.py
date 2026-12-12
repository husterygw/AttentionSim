"""Shared input/gate device service with one paired-stream calibration."""

from attention_sim.hardware.loader import load, read_profile
from attention_sim.paths.mla import gated as mla_gated


def predict(spec, *, core_us=None):
    result = mla_gated.predict(spec, core_us=core_us)
    if result["status"] != "estimated":
        return result
    h = result["geometry"]["heads"]
    profile = read_profile("mla_gated_fork.json")
    extra = 0
    if result["projection_mode"] == "parallel":
        s = result["service_us"]
        weights = 2 * (7168 * (2112 + 2 * h * 128) + 1536 * h * 192 + h * 256 * 512)
        miss = max(0, 1 - load()["l2"] / weights)
        extra = min(s["input_proj"], s["gate_proj"]) * profile[
            "contention_fraction"
        ] + miss * max(0, s["gate_proj"] - s["input_proj"])
    elapsed = result["latency_us"] + extra
    return dict(
        result,
        latency_us=elapsed,
        boundary_us=dict(result["boundary_us"], gated_module=elapsed),
        service_us=dict(result["service_us"], gate_contention=extra),
        fork_model="shared",
        fork_profile_id=profile["id"],
    )
