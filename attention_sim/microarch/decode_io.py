"""Candidate BF16 cluster data path, calibrated with grouped bulk page transfers."""

from math import ceil
from attention_sim.microarch.service_curve import curve


def estimate(plan, shape, window, base, waves, profile):
    if plan.get("merge") != "cluster" or plan.get("route") != "trtllm_gen_decode":
        return plan
    if waves["id"] != profile["waves_id"]:
        raise ValueError("incompatible page transfer profile")
    batch, heads, kv_heads, query, past = shape
    span = min(query + past, window or query + past)
    pad = min(query + past, span + 255) if window else span
    splits = plan["splits"]
    tokens = min(span, ceil(ceil(pad / 256) / splits) * 256)
    cell = profile["cells"].get(f"{batch * kv_heads}/{plan['q_tile']}/{splits}")
    if not cell or not cell["eligible"] or not 256 <= tokens <= 8192:
        return plan

    costs = dict(plan["service_us"])
    # CUTLASS startup also includes setup unrelated to Q/KV. Credit only the
    # overlap resolved by both independent controls, bounded by both services.
    first = cell["read_us"]["256"]
    overlap = min(cell["overlap_us"], first, costs["startup"])
    recurring = max(0.0, curve(cell["read_us"], tokens) - first)
    tier = "l2_bw" if plan["memory_tier"] == "l2" else "hbm"
    bandwidth = max(base[tier].values())
    io = batch * heads * query * 128 * 4
    floor = (plan["kv_unique_bytes"] + io) / bandwidth
    memory = max(floor, first + recurring + io / bandwidth)
    compute = costs["tile_pipeline"] + costs["wave_admission"]
    # Only the memory branch gets the overlap credit; a compute-limited case
    # still pays its startup in full.
    core = (
        costs["counter_clear"]
        + costs["startup"]
        + max(compute, memory - overlap)
        + costs["reduction"]
    )
    costs["data_access"] = memory - overlap
    out = dict(
        plan,
        core_us=core,
        combined_us=core + plan["update_us"],
        service_us=costs,
        io_profile_id=profile["id"],
        io_diagnostics=dict(
            first_read_us=first,
            first_joint_us=costs["startup"] + first - overlap,
            exposed_startup_us=costs["startup"] - overlap,
            overlap_us=overlap,
            recurring_read_us=recurring,
            bytes_floor_us=floor,
            compute_us=compute,
            memory_us=memory,
            split_tokens=tokens,
            memory_tier=plan["memory_tier"],
            critical="memory" if memory - overlap >= compute else "compute",
        ),
    )
    if "latency_us" in out:
        out.update(latency_us=core, dominant=max(costs, key=costs.get))
    return out
