"""Conditional SM100 head128 prediction from B200 primitive efficiencies."""

import heapq
from collections import Counter
from math import ceil, isfinite

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.dsa_prefill_resource import (
    CAPACITY,
    HEADS,
    QK,
    TILE,
    VALUE,
)

# Multipliers are design sensitivities, not measurements or statistical bounds.
CENTER = dict(
    control_clock=1.0,
    l2_rate=1.0,
    sparse_dram_rate=1.0,
    gather_latency=1.0,
    mma_util=1.0,
    cache_share=1.0,
)
FAST = dict(
    control_clock=1.25,
    l2_rate=1.25,
    sparse_dram_rate=1.25,
    gather_latency=0.75,
    mma_util=1.25,
    cache_share=1.0,
)
SLOW = dict(
    control_clock=0.75,
    l2_rate=0.75,
    sparse_dram_rate=0.5,
    gather_latency=2.0,
    mma_util=0.75,
    cache_share=0.5,
)
IO = HEADS * (2 * (QK + VALUE) + 8)


def resolve(profile, target_spec):
    if isinstance(target_spec, str):
        target_spec = {"sku": target_spec}
    if not isinstance(target_spec, dict) or not isinstance(target_spec.get("sku"), str):
        raise ValueError("target_spec requires a registered sku")
    sku = target_spec["sku"].lower()
    physical = profile["targets"].get(sku)
    keys = {"sm", "l2_bytes", "dense_bf16_flops_s", "dram_bytes_s", "scalar_flops_s"}
    if physical is None or set(target_spec) - keys - {"sku"}:
        raise ValueError("unknown target SKU or physical specification")
    target = dict(physical, **{k: target_spec[k] for k in keys if k in target_spec})
    for k in keys:
        v = target[k]
        if type(v) not in (int, float) or not isfinite(v) or v <= 0:
            raise ValueError(f"invalid target {k}")
    if type(target["sm"]) != int or target["sm"] < 2 or type(target["l2_bytes"]) != int:
        raise ValueError("expected integral SM count >=2 and integral L2 bytes")
    return sku, target


def simulate(lengths, distinct, near, source, target, p, scenario=CENTER):
    """One resident pair per query. Shared rates are apportioned over active pairs."""
    pairs = target["sm"] // 2
    source_pairs = source["sm"] // 2
    rows = len(lengths)
    active = min(rows, pairs)
    clock = scenario["control_clock"]
    l2 = p["l2_bytes_us"] * pairs / source_pairs * scenario["l2_rate"]
    dram = target["dram_bytes_s"] / 1e6 * p["dram_efficiency"]
    sparse_dram = min(target["dram_bytes_s"] / 1e6, dram * scenario["sparse_dram_rate"])
    compute = (
        TILE
        * HEADS
        * 2
        * (QK + VALUE)
        * pairs
        / (
            target["dense_bf16_flops_s"]
            / 1e6
            * min(1.0, p["mma_efficiency"] * scenario["mma_util"])
        )
    )
    scalar = target["scalar_flops_s"] / source["scalar_flops_s"]
    soft = TILE * HEADS * pairs / (p["softmax_scores_us"] * scalar)
    locality = 1.0 if near is None else near
    order_cost = 1.0 + (p["shuffle_factor"] - 1.0) * (1.0 - locality)
    useful = sum(lengths)
    footprint = rows * (IO + 4 * CAPACITY + 4) + distinct * 2 * QK
    # Warm replay: estimate compulsory streaming in excess of capacity. Concurrent
    # Q/output and KV windows also compete for L2 within a single wave.
    capacity = target["l2_bytes"] * scenario["cache_share"]
    spilled = max(0.0, 1.0 - capacity / footprint)
    kv_working_set = distinct * 2 * QK
    available = max(0.0, capacity - active * IO)
    kv_spilled = max(0.0, 1.0 - available / kv_working_set)
    misses = min(
        1.0, spilled * distinct / useful + kv_spilled * p["private_miss_fraction"]
    )
    sparse_bytes_per_slot = 2 * QK * misses
    shell = max(p["shell_us"] / clock, IO * active / l2, IO * spilled * active / dram)
    # B200 gather-only slope includes issue, cache service and address dependencies.
    # Use it as an issue floor, with independent shared bandwidth limits.
    issue = p["gather_issue_us"] * order_cost / clock
    miss_penalty = 1.0 + misses * (scenario["gather_latency"] - 1.0)

    def gather(valid):
        return max(
            issue * miss_penalty,
            (valid * 2 * (QK + VALUE) + 8 * TILE) * active / l2,
            valid * sparse_bytes_per_slot * active / sparse_dram,
        )

    def steady(valid):
        return max(soft, compute, gather(valid))

    costs = {}
    counts = Counter(lengths)
    issued = 0
    for k, count in counts.items():
        tiles = ceil(k / TILE)
        tail = k - (tiles - 1) * TILE
        issued += count * tiles * TILE
        first = p["first_sync_us"] / clock + compute + soft + gather(min(k, TILE))
        later = max(0, tiles - 2) * steady(TILE) + (steady(tail) if tiles > 1 else 0.0)
        costs[k] = shell + first + later
    # Start rows becoming runnable at the same instant as a cohort. Older
    # resident rows retain their assigned duration; there is no wave barrier.
    free = [0.0] * active
    start = 0
    while start < rows:
        now = free[0]
        released = 0
        while free and free[0] == now:
            heapq.heappop(free)
            released += 1
        dispatch = min(released, rows - start)
        live = len(free) + dispatch
        fraction = (live - 1) / max(1, pairs - 1)
        if start == 0:
            saving = p["fill_high_us"] * min(1.0, 2 * (1 - fraction)) + p[
                "fill_low_us"
            ] * max(0.0, 1 - 2 * fraction)
        else:
            saving = p["tail_fill_us"] * (1 - fraction)
        for k in lengths[start : start + dispatch]:
            heapq.heappush(free, now + max(costs[k] - saving / clock, compute))
        start += dispatch
    attention = p["launch_us"] + max(free)
    # Map work scans a fixed 2048 slots per row. Resident rows use L2;
    # overflow can additionally hit the off-chip streaming bound.
    map_work = (rows - 1) / p["map_rows_us"]
    l2_scale = l2 / p["l2_bytes_us"]
    map_service = max(
        map_work / l2_scale,
        map_work / scalar,
        map_work * spilled * source["dram_bytes_s"] / target["dram_bytes_s"],
    )
    mapping = p["map_start_us"] + map_service
    return dict(
        latency_us=mapping + attention,
        attention_us=attention,
        mapping_us=mapping,
        clusters=pairs,
        tiles=issued // TILE,
        issued_flops=issued * HEADS * 2 * (QK + VALUE),
        selected_pairs=useful,
        footprint_bytes=footprint,
        fused_l2_bytes=rows * IO + useful * 2 * (QK + VALUE) + issued * 8 + rows * 4,
        fused_dram_bytes=rows * IO * spilled + useful * sparse_bytes_per_slot,
    )


def estimate(b, n, near, distinct, target_spec, base_path=None, profile_path=None):
    profile = read_profile("dsa_portable.json", profile_path)
    if (
        profile["kind"] != "dsa_sm100_portable"
        or profile["base_id"] != load(base_path)["id"]
    ):
        raise ValueError("incompatible portable profile")
    sku, target = resolve(profile, target_spec)
    source = profile["targets"]["b200"]
    lengths = [min(i, CAPACITY) for i in range(1, n + 1)] * b

    def run(t, s):
        return simulate(lengths, distinct, near, source, t, profile["parameters"], s)

    center = run(target, CENTER)
    local_us = run(source, CENTER)["latency_us"]
    times = {}
    labels = []
    center_effects = {}
    for name, scenario in (("center", CENTER), ("fast", FAST), ("slow", SLOW)):
        total = (
            center["latency_us"]
            if name == "center"
            else run(target, scenario)["latency_us"]
        )
        times[name] = total
        effects = {}
        for key in ("dense_bf16_flops_s", "scalar_flops_s", "dram_bytes_s", "l2_rate"):
            t, s = target.copy(), scenario.copy()
            if key == "l2_rate":
                s[key] *= 2
            else:
                t[key] *= 2
            effects[key] = 100 * (1 - run(t, s)["latency_us"] / total)
        winner = max(effects, key=effects.get)
        significant = sorted(effects.values(), reverse=True)
        labels.append(
            winner if significant[0] - significant[1] >= 3.0 else "undetermined"
        )
        if name == "center":
            center_effects = effects
    return dict(
        status="estimated",
        family="dsa",
        boundary="core",
        phase="prefill",
        model="portable",
        route="sparse_mqa",
        profile_id=profile["id"],
        target_sku=sku,
        target_spec=target,
        latency_us=center["latency_us"],
        core_us=center["latency_us"],
        service_us=dict(mapping=center["mapping_us"], attention=center["attention_us"]),
        b200_latency_ratio=center["latency_us"] / local_us,
        scenario_us=times,
        sensitivity_pct=center_effects,
        bottleneck=labels[0] if len(set(labels)) == 1 else "undetermined",
        geometry=dict(
            batch=b,
            query_per_request=n,
            near_slot_fraction=near,
            output_shape=[b * n, HEADS, VALUE],
        ),
        selection="ordered_assumption" if near is None else "explicit",
        attention_resources=center,
        calibrated_parameters=list(profile["parameters"]),
    )
