"""Compose isolated compressor stages at the caller's device timing boundary."""
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v4 import prepared_compressor as v4_compressor


def predict(spec, path=None):
    base = v4_compressor.predict(spec, path)
    p = read_profile("compressor_timing.json")
    ratio = 4 if spec["variant"] == "csa" else 128
    n = base["new_commits"]
    overlap = ratio == 4 and base["logical_state_read_bytes"] > n * 4 * 4096
    stages = dict(base["service_us"])
    if overlap:
        stages["pool_norm_rope_store"] += p["overlap_extra_us"]
    graph_cost = p["graph_intercept_us"] / 8
    for key in stages:
        if stages[key]:
            stages[key] -= graph_cost
    full = base["execution"] == "full"
    stages["timing_boundary"] = graph_cost if full else p["eager_intercept_us"]
    old = base["latency_us"]
    total = sum(stages.values())
    return dict(base, latency_us=total, service_us=stages,
                timing_profile_id=p["id"], overlap_used=overlap,
                calibrated_active=base["calibrated_active"] + 1 + int(overlap) + int(not full),
                calibrated_profile_total=base["calibrated_profile_total"] + 3,
                latency_scenario_us=[max(0.,v+total-old) for v in base["latency_scenario_us"]])
