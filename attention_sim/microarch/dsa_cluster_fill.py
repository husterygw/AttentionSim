"""Measured single-wave service correction for the paired-CTA pipeline."""
from attention_sim.hardware.loader import read_profile
from attention_sim.microarch import dsa_pipeline


def profiles(base_path=None, profile_path=None):
    from attention_sim.hardware.loader import load
    base = load(base_path)
    p = read_profile("dsa_cluster_pipeline.json", profile_path)
    if p["kind"] != "dsa_head128_pipeline" or p["base_id"] != base["id"]:
        raise ValueError("incompatible SM100 paired-CTA profile")
    return base, p


def correct(worker, rows, profile):
    # Multi-wave work starts on a full machine. Only correct a single
    # underfilled wave. Below half occupancy use the measured half-wave
    # service as a conservative floor rather than extrapolating to zero.
    clusters = worker["cluster_count"]
    fill = min(1., max(0.5, rows/clusters))
    saving = min((1-fill)*profile["single_wave_fill_us"], worker["critical_cluster_us"]["first_tile_us"])
    worker["critical_cluster_us"]["first_tile_us"] -= saving
    worker["attention_us"] -= saving
    worker["single_wave_saving_us"] = saving


def fused(lengths, distinct, base, profile):
    worker = dsa_pipeline.fused(lengths, distinct, base, profile)
    correct(worker, len(lengths), profile)
    return worker


def estimate(b, n, near, distinct, base_path=None, profile_path=None):
    from attention_sim.hardware.loader import profile_path as bundled
    path = profile_path or bundled("dsa_cluster_pipeline.json")
    base, p = profiles(base_path, path)
    result = dsa_pipeline.estimate(b, n, near, distinct, base_path, path)
    worker = result["attention_resources"]
    correct(worker, b*n, p)
    result["service_us"]["attention"] = worker["attention_us"]
    total = sum(result["service_us"].values())
    result.update(latency_us=total, core_us=total, order_sensitivity_us=dict(ordered=total, shuffled_limit=total))
    result["calibrated_parameters"].append("single_wave_fill_us")
    return result
