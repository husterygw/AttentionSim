"""SM100 head128 sparse prefill with separately calibrated issued-tile and payload costs."""
import heapq
from collections import Counter
from math import ceil

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.dsa_prefill_resource import CAPACITY, HEADS, QK, TILE, VALUE


def profiles(base_path=None, profile_path=None):
    base = load(base_path)
    profile = read_profile("dsa_pipeline.json", profile_path)
    if profile["kind"] != "dsa_head128_pipeline" or profile["base_id"] != base["id"]:
        raise ValueError("incompatible sparse pipeline profile")
    return base, profile


def fused(lengths, distinct, base, profile):
    rates = profile["timing"]
    clusters = base["sm"] // 2
    histogram = Counter(lengths)
    work = {}
    issued = selected = 0
    for k, rows in histogram.items():
        tiles = ceil(k/TILE)
        tail = k - (tiles-1)*TILE
        issued += rows*tiles*TILE
        selected += rows*k
        soft = TILE * HEADS * clusters / profile["soft_scores_per_us"]

        def tile_time(valid):
            # Unissued payload can reduce gather time, up to the remaining
            # compute critical path. Charge launch/issue for every executed tile.
            saved = min((TILE-valid)*rates["gather_us_per_valid"], rates["gather_full_us"])
            serial = rates["serial_tile_us"] - saved
            overlap = rates.get("paired_saving_us", 0.)
            return max(soft, rates["compute_full_us"], rates["gather_full_us"]-saved, serial-overlap)
        full = tile_time(TILE)
        terminal = tile_time(tail)
        # The first tile includes pipeline fill and drain as measured by
        # subtracting an otherwise identical zero-tile shell.
        first = rates["first_tile_us"] + soft
        if tiles == 1:
            first = max(0., first-(full-terminal))
        work[k] = (rates["shell_us"], first, max(0, tiles-2)*full,
                   terminal if tiles > 1 else 0.)
    # Carry breakdown of the critical cluster alongside its next available time.
    free = [(0., i) for i in range(clusters)]
    parts = [[0.]*4 for _ in free]
    for k in lengths:
        done, cluster = free[0]
        for i, delay in enumerate(work[k]):
            parts[cluster][i] += delay
        heapq.heapreplace(free, (done+sum(work[k]), cluster))
    elapsed, critical = max(free)
    service = dict(zip(("row_shell_us", "first_tile_us", "steady_tiles_us", "last_tile_us"),
                       parts[critical], strict=True))
    rows = len(lengths)
    io = rows*HEADS*(2*QK+2*VALUE+8)
    kv = selected*2*(QK+VALUE)
    footprint = io + rows*(4*CAPACITY+4) + distinct*2*QK
    hbm = io+distinct*2*QK if footprint > base["l2"] else 0
    l2 = io+kv+8*issued+4*rows
    bounds = dict(tensor=issued/TILE*rates["compute_full_us"]/clusters,
                  gather=issued/TILE*rates["gather_full_us"]/clusters,
                  softmax=issued*HEADS/profile["soft_scores_per_us"],
                  l2=l2/max(base["l2_bw"].values()), hbm=hbm/max(base["hbm"].values()))
    return dict(attention_us=elapsed+rates["launch_us"], selected_pairs=selected,
                issued_pairs=issued, tiles=issued//TILE, tensor_flops=2*HEADS*issued*(QK+VALUE),
                kv_requested_bytes=kv, l2_requested_bytes=l2,
                hbm_bytes=hbm,
                working_set_bytes=footprint, unique_kv_rows=distinct, cluster_count=clusters,
                critical_cluster_us=dict(launch_us=rates["launch_us"], **service),
                resource_bounds_us=bounds, limiting_resource_candidate="undetermined",
                bottleneck="undetermined")


def estimate(b, n, near, distinct, base_path=None, profile_path=None):
    base, profile = profiles(base_path, profile_path)
    lengths = [min(i,CAPACITY) for i in range(1,n+1)]*b
    worker = fused(lengths, distinct, base, profile)
    mapping = profile["map_one_us"] + (b*n-1)/profile["map_rows_per_us"]
    total = mapping + worker["attention_us"]
    parameters = [*profile["timing"], "soft_scores_per_us", "map_one_us", "map_rows_per_us"]
    return dict(status="estimated", family="dsa", phase="prefill", boundary="core",
                route="sparse_mqa", model="resource", profile_id=profile["id"],
                selection="ordered_assumption" if near is None else "explicit",
                latency_us=total, core_us=total, service_us=dict(mapping=mapping, attention=worker["attention_us"]),
                composition_us=0., geometry=dict(batch=b, query_per_request=n, selected_pairs=worker["selected_pairs"],
                         visible_pairs=b*n*(n+1)//2, near_slot_fraction=near, output_shape=[b*n,HEADS,VALUE]),
                mapping_work=dict(index_slots=b*n*CAPACITY,
                                  logical_bytes=b*n*(8*CAPACITY+8)+worker["selected_pairs"]*4),
                order_sensitivity_us=dict(ordered=total, shuffled_limit=total),
                calibrated_parameters=parameters, attention_resources=worker)
