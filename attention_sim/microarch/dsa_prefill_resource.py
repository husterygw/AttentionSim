"""SM100 BF16 sparse prefill from issued tiles, independent rates and CTA waves."""
import heapq
from collections import Counter
from math import ceil

from attention_sim.hardware.loader import load, read_profile

HEADS = 128
TILE = 128
QK = 576
VALUE = 512
CAPACITY = 2048


def profiles(base_path=None, profile_path=None):
    base = load(base_path)
    resource = read_profile("dsa_prefill_resource.json", profile_path)
    if resource["kind"] != "dsa_sm100_head128_resource" or resource["base_id"] != base["id"]:
        raise ValueError("incompatible SM100 resource profile")
    return base, resource


def fused(lengths, distinct_slots, near, base, rates):
    """Warm replay. Each query occupies one 2-SM cluster until its last KV tile."""
    counts = Counter(lengths)
    rows = len(lengths)
    clusters = base["sm"] // 2
    # Q, output, max and LSE, plus fixed-width physical indices and valid counts.
    io_per_row = HEADS * (2 * QK + 2 * VALUE + 8)
    footprint = rows * (io_per_row + 4 * CAPACITY + 4) + distinct_slots * QK * 2
    # Capacity model: warm whole-fixture replay, with a cacheable shared KV working set.
    streaming = footprint > base["l2"]
    hbm_per_row = io_per_row + distinct_slots * QK * 2 / rows if streaming else 0
    tier = "streaming" if distinct_slots * QK * 2 > base["l2"] else "resident"
    gather_us_per_byte = (near / rates[f"gather_{tier}_ordered"]
                          + (1 - near) / rates[f"gather_{tier}_shuffled"])
    l2_rate = max(base["l2_bw"].values())
    hbm_rate = max(base["hbm"].values())
    demands = Counter()
    durations = {}
    issued = useful = kv_bytes = index_bytes = 0
    for k, multiplicity in counts.items():
        blocks = max(1, ceil(k / TILE))
        slots = blocks * TILE
        useful += k * multiplicity
        issued += slots * multiplicity
        payload = k * 2 * (QK + VALUE)
        kv_bytes += payload * multiplicity
        # Both gather loops read the same physical IDs.
        indices = 2 * slots * 4 + 4
        index_bytes += indices * multiplicity
        qk = 2 * HEADS * slots * QK / rates["qk_flops_per_us"]
        pv = 2 * HEADS * slots * VALUE / rates["pv_flops_per_us"]
        soft = HEADS * slots / rates["soft_scores_per_us"]
        bounds = dict(tensor=qk + pv, softmax=soft, gather=payload * gather_us_per_byte,
                      l2=(io_per_row + indices + payload) / l2_rate,
                      hbm=hbm_per_row / hbm_rate)
        for key, value in bounds.items():
            demands[key] += value * multiplicity
        # For the first tile, QK precedes softmax and PV. Subsequent tiles overlap.
        compute_pipe = (qk + pv + soft) / blocks + (1 - 1 / blocks) * max(qk + pv, soft)
        durations[k] = clusters * max(compute_pipe, *bounds.values())
    free = [0.] * clusters
    for k in lengths:
        heapq.heapreplace(free, free[0] + durations[k])
    latency = rates["launch_us"] + max(free)
    ranked = demands.most_common()
    candidate = ranked[0][0] if ranked[0][1] > 1.1 * ranked[1][1] else "mixed"
    return dict(attention_us=latency, resource_bounds_us=dict(demands),
                limiting_resource_candidate=candidate, selected_pairs=useful,
                issued_pairs=issued, tiles=issued // TILE, tensor_flops=2 * HEADS * issued * (QK + VALUE),
                kv_requested_bytes=kv_bytes, l2_requested_bytes=kv_bytes + index_bytes + rows * io_per_row,
                hbm_bytes=hbm_per_row * rows, unique_kv_rows=distinct_slots,
                cluster_count=clusters, working_set_bytes=footprint)


def estimate(b, n, near, distinct_slots, base_path=None, profile_path=None):
    base, profile = profiles(base_path, profile_path)
    rates = profile["rates"]
    lengths = [min(i, CAPACITY) for i in range(1, n + 1)] * b
    worker = fused(lengths, distinct_slots, 1. if near is None else near, base, rates)
    mapping = rates["map_one_us"] + (len(lengths) - 1) / rates["map_rows_per_us"]
    attention = worker["attention_us"]
    return dict(status="estimated", family="dsa", phase="prefill", boundary="core",
                route="sparse_mqa", model="resource", profile_id=profile["id"],
                selection="ordered_assumption" if near is None else "explicit",
                latency_us=mapping + attention, core_us=mapping + attention,
                service_us=dict(mapping=mapping, attention=attention), composition_us=0.,
                geometry=dict(batch=b, query_per_request=n, selected_pairs=worker["selected_pairs"],
                              visible_pairs=b * n * (n + 1) // 2, near_slot_fraction=near,
                              output_shape=[b * n, HEADS, VALUE]),
                mapping_work=dict(index_slots=len(lengths)*CAPACITY,
                                  logical_bytes=len(lengths)*(8*CAPACITY+8)+worker["selected_pairs"]*4),
                order_sensitivity_us={order: mapping + fused(lengths, distinct_slots, f, base, rates)["attention_us"]
                                      for order, f in (("ordered", 1.), ("shuffled_limit", 0.))},
                attention_resources=worker)
