"""Long-KV page-transfer critical path for the B200 BF16 cluster kernel."""

from math import ceil
from attention_sim.microarch.service_curve import curve


def estimate(plan, shape, window, base, waves, profile):
    if plan.get("merge") != "cluster" or plan.get("route") != "trtllm_gen_decode":
        return plan
    if profile["waves_id"] != waves["id"]:
        raise ValueError("incompatible page pipeline profile")
    b, h, g, q, p = shape
    length = q + p
    splits = plan["splits"]
    if length < (4096 if splits == 8 else 8192) or window and window < length:
        return plan
    cell = profile["cells"].get(f"{b * g}/{plan['q_tile']}/{splits}")
    if not cell or not cell["eligible"] or length > max(map(int, cell["first"])):
        return plan
    blocks = ceil(length / (256 * splits))
    first = curve(cell["first"], length)
    per_tile = curve(cell["steady_per_tile"], length)
    drain = curve(cell["drain"], length)
    bw = max(base["l2_bw" if plan["memory_tier"] == "l2" else "hbm"].values())
    io = b * h * q * 512
    floor = (plan["kv_unique_bytes"] + io) / bw
    costs = dict(plan["service_us"])
    costs["data_access"] = max(floor, first + blocks * per_tile + drain + io / bw)
    compute = costs["tile_pipeline"] + costs["wave_admission"]
    core = (
        costs["startup"]
        + costs["counter_clear"]
        + max(compute, costs["data_access"])
        + costs["reduction"]
    )
    result = dict(
        plan,
        core_us=core,
        combined_us=core + plan["update_us"],
        service_us=costs,
        page_profile_id=profile["id"],
        page_diagnostics=dict(
            depth=profile["depth"],
            split_tiles=blocks,
            first_page_us=first,
            steady_per_tile_us=per_tile,
            drain_us=drain,
            bandwidth_floor_us=floor,
            data_access_us=costs["data_access"],
            compute_us=compute,
            critical="memory" if costs["data_access"] >= compute else "compute",
        ),
    )
    if "latency_us" in result:
        result.update(latency_us=core, dominant=max(costs, key=costs.get))
    return result
