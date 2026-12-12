"""SM100 resources for prepared E4M3 DSA decode index scoring and selection."""

from dataclasses import asdict
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.dsa.indexer import shape
from attention_sim.solvers.resource import solve

PROFILE = "dsa_indexer_resource.json"
PAGE = 64
KEY_BYTES = 132
PAGE_BYTES = PAGE * KEY_BYTES
SPLIT = 256
CAPACITY = 65536
TOPK = 2048


def load_indexer_profile(hardware, path=None):
    profile = read_profile(PROFILE, path)
    if (profile.get("kind"), profile.get("base_id")) != ("b200_dsa_indexer_decode", hardware["id"]):
        raise ValueError("incompatible B200 DSA indexer profile")
    return profile


def selection_route(batch, length):
    if batch <= 64:
        return "cooperative", "cooperative"
    return "persistent", "sampled" if length == CAPACITY else "filtered"


def selection_launch(batch, length):
    backend, kernel = selection_route(batch, length)
    if backend == "cooperative":
        cluster = next(ctas for limit, ctas in ((4, 16), (8, 8), (33, 4), (64, 2)) if batch <= limit)
        return [batch, cluster, 1], cluster
    return [batch, 1, 1], 1


def scan_geometry(b, n, sm):
    per_row = ceil(n / SPLIT)
    splits = b * per_row
    full, remainder = divmod(splits, sm)
    active = min(splits, sm)
    starts = (i * full + min(i, remainder) for i in range(1, active))
    q_tiles = b + sum(start % per_row != 0 for start in starts)
    return dict(scan_grid=[sm, 1, 1], active_scan_ctas=active, split_tokens=SPLIT, splits=splits,
                max_splits_per_cta=ceil(splits / sm), one_query_tiles=q_tiles,
                valid_candidates=b * n, issued_candidate_slots=splits * SPLIT,
                logical_tensor_flops=2 * b * n * 64 * 128, issued_tensor_flops=2 * splits * SPLIT * 128 * 128,
                selected_per_request=min(n, TOPK), index_output_shape=[b, TOPK])


def scan_payload(b, n, geometry):
    pages = b * ceil(n / PAGE)
    return dict(unique_index_cache_bytes=pages * PAGE_BYTES,
                requested_index_cache_bytes=geometry["splits"] * (SPLIT // PAGE) * PAGE_BYTES,
                page_table_bytes=pages * 4, q_weight_bytes=geometry["one_query_tiles"] * 128 * (128 + 4),
                logits_valid_bytes=b * n * 4, logits_tile_bytes=geometry["issued_candidate_slots"] * 4)


def cache_miss_fraction(payload, hardware, measured, state):
    if state == "cold":
        return 1.
    lower, upper = measured["l2_fill_transition"]
    demand = (payload["unique_index_cache_bytes"] + payload["logits_valid_bytes"]) / hardware["inventory"]["l2_bytes"]
    return max(0., min(1., (demand - lower) / (upper - lower)))


def scan_traffic(payload, fraction, measured):
    miss_bytes = fraction * payload["unique_index_cache_bytes"]
    store_bytes = payload["logits_tile_bytes"] * measured["logit_sector_factor"]
    l2 = (payload["requested_index_cache_bytes"] + payload["page_table_bytes"] + payload["q_weight_bytes"]
          + store_bytes + miss_bytes * measured["l2_miss_extra"])
    return dict(scan_l2_bytes=l2, index_hbm_read_bytes=miss_bytes,
                scan_hbm_bytes=miss_bytes + fraction * payload["logits_valid_bytes"])


def selection_features(b, n, hardware, model):
    _, kernel = selection_route(b, n)
    grid, cluster = selection_launch(b, n)
    output_bytes = 4 * b * TOPK
    selected_path = n > TOPK
    score_bytes = 4 * b * n if selected_path else 0
    long_cooperative = kernel == "cooperative" and n > 16384
    long_filtered = kernel == "filtered" and n > 32768
    read_factor = model["read_factor_long"] if long_filtered else model["read_factor"]
    l2_bytes = (score_bytes * read_factor + output_bytes * model["output_sector_factor"]
                + (b * cluster * model.get("partial_workspace_bytes_per_cta", 0.) if long_cooperative else 0.))
    l2_rate = stream_rate(hardware, "l2", PAGE_BYTES, min(hardware["inventory"]["sm_count"], b * cluster))
    if kernel == "sampled":
        features = (1.,)
    else:
        extent = min(n, 16384) if kernel == "cooperative" else n
        features = (1., float(selected_path), max(0, extent - TOPK) / 16384, float(long_cooperative or long_filtered))
    return features, l2_rate, dict(topk_grid=grid, topk_cluster_ctas=cluster, topk_logit_payload_bytes=score_bytes,
                                   index_output_bytes=output_bytes, topk_l2_bytes=l2_bytes)


def predict(spec, hardware, profile, *, trace=False):
    normalized = dict(spec)
    if (normalized.pop("phase", "decode") != "decode" or normalized.pop("target_spec", "b200") != "b200"
            or normalized.get("boundary") != "indexer"):
        return dict(status="unsupported", reason="expected prepared B200 DSA decode indexer")
    state = normalized.pop("cache", "warm")
    try:
        b, n = shape(normalized)
    except (KeyError, TypeError, ValueError) as error:
        return dict(status="unsupported", reason=str(error))
    if b > 128 or n > CAPACITY or state not in ("warm", "cold"):
        return dict(status="unsupported", reason="requires B=1–128, visible KV=1–65536 and warm or cold index cache")

    route, kernel = selection_route(b, n)
    if kernel not in profile.get("verified_kernels", profile["selection"]):
        return dict(status="unsupported", reason="this native Top-K route has no verified profile")
    scan = profile["scan"]
    geometry = scan_geometry(b, n, hardware["inventory"]["sm_count"])
    payload = scan_payload(b, n, geometry)
    fraction = cache_miss_fraction(payload, hardware, scan, state)
    traffic = scan_traffic(payload, fraction, scan)
    active = geometry["active_scan_ctas"]
    top = profile["selection"][kernel]
    features, selection_rate, selection = selection_features(b, n, hardware, top)
    selector = sum(work * coefficient for work, coefficient in zip(features, top["service_us"], strict=True))
    resources = (Resource("launch", "us"), Resource("tensor_and_reduce", "us"), Resource("selector", "us"),
                 Resource("scan_l2", "byte", rate_per_us=stream_rate(hardware, "l2", PAGE_BYTES, active)),
                 Resource("scan_hbm", "byte", rate_per_us=stream_rate(hardware, "hbm", PAGE_BYTES, active) * scan["hbm_rate_ratio"]),
                 Resource("select_l2", "byte", rate_per_us=selection_rate))
    ops = (
        PhysicalOp("start", "scan_launch_and_first_split", "scan", ResourceDemand("launch", scan["launch_us"], "us")),
        PhysicalOp("ready", "scan_first_operand_ready", "scan", ResourceDemand("launch",
                   fraction * scan.get("cold_first_split_us", 0.), "us"), ("start",)),
        PhysicalOp("tensor", "tensor_and_weighted_reduce", "scan", ResourceDemand("tensor_and_reduce",
                   (geometry["max_splits_per_cta"] - 1) * scan["split_service_us"], "us"), ("ready",)),
        PhysicalOp("l2", "index_k_q_and_logits_l2", "scan", ResourceDemand("scan_l2",
                   traffic["scan_l2_bytes"] * scan["l2_exposed_fraction"], "byte"), ("ready",)),
        PhysicalOp("hbm", "index_cache_and_logits_hbm", "scan", ResourceDemand("scan_hbm", traffic["scan_hbm_bytes"], "byte"), ("ready",)),
        PhysicalOp("select", "topk_local_selection", "topk", ResourceDemand("selector", selector, "us"), ("tensor", "l2", "hbm")),
        PhysicalOp("select_l2", "topk_exposed_l2", "topk", ResourceDemand("select_l2",
                   selection["topk_l2_bytes"] * top["l2_exposed_ratio"], "byte"), ("select",)),
    )
    plan = KernelPlan("b200_dsa_paged_indexer", resources, (Workgroup("scan", "paged_logits"), Workgroup("topk", kernel)), ops)
    result = solve(plan)
    scan_us = result.intervals["select"].start_us
    scan_bound = max(("tensor", "l2", "hbm"), key=lambda key: result.intervals[key].end_us)
    return dict(status="estimated", family="dsa", phase="decode", boundary="indexer", latency_us=result.makespan_us,
                service_us=dict(scan=scan_us, topk=result.makespan_us - scan_us),
                route=dict(scan="deep_gemm_fp8_paged_mqa_logits", topk=route, topk_kernel=kernel),
                geometry=dict(geometry, topk_grid=selection["topk_grid"], topk_cluster_ctas=selection["topk_cluster_ctas"]),
                traffic=dict(payload, **traffic, **{k: v for k, v in selection.items() if k.endswith("_bytes")}),
                scan_critical_service=scan_bound, cache_assumption=state, index_cache_dtype="fp8_e4m3", logits_dtype="fp32",
                profile_id=profile["id"], hardware_profile_id=hardware["id"],
                **({"trace": [dict(stage=op.label, resource=op.demand.resource, **asdict(result.intervals[op.id]))
                              for op in plan.ops]} if trace else {}))
