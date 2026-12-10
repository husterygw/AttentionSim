"""Solve a fixed worker mainloop, exposed page access and applicable partial reduction."""

from math import ceil
from attention_sim.microarch.service_curve import curve
from attention_sim.schedules.mla import launch


def worker_time(kernel, n, depth, last, step):
    table = kernel["service"]
    limit = max(map(int, table))

    def cost(metric):
        return curve({w: x[metric] for w, x in table.items()}, n)

    full = cost("first_us") + (depth - 1) * cost("next_us")
    return max(0.0, full + curve(kernel["tail_delta_us"], last)) * max(1.0, n / limit)


def partial_time(profile, kind, tile, heads, splits):
    by_s = profile["partial_us"][f"{kind}/{tile}"]
    by_heads = {}
    for s, pts in by_s.items():
        limit = max(map(int, pts))
        by_heads[s] = curve(pts, heads) * max(1.0, heads / limit)
    last = max(map(int, by_heads))
    return curve(by_heads, splits) * max(1.0, splits / last)


def estimate(b, h, k, budget, base, p):
    s = launch(b, h, k, budget)
    n, step, qt = s["workers"], s["token_tile"], s["head_tile"]
    parts, width, peers = s["splits"], s["v_per_cta"], s["cta_group"]
    kernel = p["worker"][f"{qt}/{width}/{peers}"]
    tiles = ceil(k / step)
    depth = s["max_serial_tiles"]
    # Only the last slice can end on a partial tile. A full-length peer can be critical.
    last = (k - 1) % step + 1 if parts == 1 else step
    resident = worker_time(kernel, n, depth, last, step)
    pages = ceil(k / 64)
    element_bytes = p.get("input_element_bytes", 2)
    cache = b * k * 576 * element_bytes
    operand = b * h * (576 * element_bytes + 512 * 2)
    idx = b * pages * 4
    tier = "l2" if cache + operand + idx <= base["l2"] else "hbm"
    io = (cache + idx) / curve(p["page_bytes_per_us"][tier], n)
    extra = io * curve(p["private_page_increment"][tier], n)
    # Physical bandwidth floor uses the saturated curve; the matched hot/private
    # worker difference supplies the non-overlapping memory service.
    floor = (cache + idx + operand) / max(p["page_bytes_per_us"][tier].values())
    body = max(resident + extra, floor)
    merge = partial = 0
    if parts > 1:
        padded = ceil(h / qt) * qt
        lanes = 512 // (width * peers)
        partial = b * parts * padded * (512 * 2 + 8 * lanes)
        merge = partial_time(p, "publish", qt, b * padded, parts) + partial_time(
            p, "reduce", qt, b * padded, parts
        )
        if s["merge"] == "separate":
            merge += p["launch_us"]
    total = p["launch_us"] + body + merge
    components = dict(
        resident_mainloop=resident, exposed_page_io=body - resident, split_merge=merge
    )
    return dict(
        status="estimated",
        family="mla",
        boundary="core",
        route="flashinfer_mla_decode",
        profile_id=p["id"],
        latency_us=total,
        core_us=total,
        launch_us=p["launch_us"],
        dominant=max(components, key=components.get),
        service_us=components,
        schedule=s,
        geometry=dict(
            batch=b,
            heads=h,
            kv_tokens=k,
            pages_per_request=pages,
            tail_tokens=(k - 1) % 64 + 1,
            latent_output_dim=512,
            cache_bytes=cache,
            allocated_cache_bytes=b * pages * 64 * 576 * element_bytes,
            q_and_output_bytes=operand,
            page_table_bytes=idx,
            partial_bytes=partial,
            assumed_memory_tier=tier,
            score_elements=b * h * k,
            qk_flops=2 * b * h * k * 576,
            pv_flops=2 * b * h * k * 512,
            group_logical_operand_bytes=element_bytes
            * b
            * k
            * s["grid"][1]
            * (576 + width * peers),
            operand_accounting="QK and PV input operands before on-chip reuse, per cooperating group",
            measured_dram_read_bytes=None,
        ),
        independent_service_estimates_us=dict(page_read=io, saturated_floor=floor),
    )
