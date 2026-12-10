"""Same-page BF16 cluster calibration on the total valid KV length."""

from attention_sim.microarch.service_curve import curve
from attention_sim.microarch.pipeline import pipeline


def estimate(plan, shape, window, base, waves, profile):
    if plan.get("merge") != "cluster" or plan.get("route") != "trtllm_gen_decode":
        return plan
    if profile["waves_id"] != waves["id"]:
        raise ValueError("incompatible paired split profile")
    batch, h, g, q, past = shape
    length = q + past
    groups = batch * g
    heads = h // g
    splits = plan["splits"]
    key = f"{groups}/{plan['q_tile']}/{splits}"
    cell = profile["cells"].get(key)
    if not cell or not cell["eligible"] or (window and window < length):
        return plan
    service = cell["exposed_page_us"]
    if not min(map(int, service)) <= length <= max(map(int, service)):
        return plan
    # The independent fixed-pipeline probe provides the absolute two-split
    # startup anchor. Only the setup difference is identifiable in the paired run.
    anchor = pipeline(
        base["routes"]["decode"], min(base["sm"], 2 * groups), heads, 1, 1
    )[0]
    costs = dict(plan["service_us"])
    costs["startup"] = max(0, anchor + cell["setup_delta_us"])
    exposed = curve(service, length)
    io = batch * h * q * 512
    bw = max(base["l2_bw" if plan["memory_tier"] == "l2" else "hbm"].values())
    floor = (plan["kv_unique_bytes"] + io) / bw
    costs["data_access"] = max(floor, exposed + io / bw)
    dsm = profile["merge_us"].get(key, {})
    if dsm and min(map(int, dsm)) <= heads <= max(map(int, dsm)):
        costs["reduction"] = curve(dsm, heads)
    compute = costs["tile_pipeline"] + costs["wave_admission"]
    core = (
        costs["counter_clear"]
        + costs["startup"]
        + max(costs["data_access"], compute)
        + costs["reduction"]
    )
    result = dict(
        plan,
        core_us=core,
        combined_us=core + plan["update_us"],
        service_us=costs,
        io_profile_id=profile["id"],
        io_diagnostics=dict(
            groups=groups,
            splits=splits,
            valid_tokens=length,
            startup_anchor_us=anchor,
            setup_delta_us=cell["setup_delta_us"],
            exposed_page_us=exposed,
            bytes_floor_us=floor,
            merge_us=costs["reduction"],
            compute_us=compute,
            critical="memory" if costs["data_access"] >= compute else "compute",
        ),
    )
    if "latency_us" in result:
        result.update(latency_us=core, dominant=max(costs, key=costs.get))
    return result
