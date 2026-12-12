"""B200 CSA decode indexer with the shared FP8 DeepGEMM scan resources."""

from dataclasses import asdict
from itertools import accumulate
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.deepseek_v4 import decode
from attention_sim.paths.dsa import decode_indexer as scan_model
from attention_sim.problem import integer
from attention_sim.solvers.resource import solve

PROFILE = "v4_csa_indexer_resource.json"
TOPK, RATIO, VISIBLE_LIMIT = 512, 4, 262144
SAMPLED_HOST_LIMIT = 98304
COOPERATIVE_HISTOGRAM_LIMIT = 16384
PAGE = scan_model.PAGE
PAGE_BYTES = scan_model.PAGE_BYTES


def shape(spec):
    if spec.get("variant") != "csa" or spec.get("boundary") != "indexer":
        raise ValueError("requires the V4.0 CSA decode indexer")
    fields = dict(spec)
    if (fields.pop("cache_dtype", "fp8_e4m3") != "fp8_e4m3"
            or integer(fields.pop("topk", TOPK), "topk") != TOPK):
        raise ValueError("requires the default FP8 CSA index cache and Top-K 512")
    d = decode.shape(dict(fields, variant="swa", boundary="core"))
    if max(d.past) >= VISIBLE_LIMIT:
        raise ValueError("CSA prepared indexer covers visible length up to 262144")
    return d


def dispatch(b, visible):
    if b <= 64:
        grid, cluster = scan_model.selection_launch(b, 1)
        return "cooperative", grid, cluster
    kernel = "sampled" if max(visible) >= SAMPLED_HOST_LIMIT else "filtered"
    return kernel, [b, 1, 1], 1


def geometry(past, sm):
    visible = [p + 1 for p in past]
    lengths = [n // RATIO for n in visible]
    splits = [ceil(n / scan_model.SPLIT) for n in lengths]
    total = sum(splits)
    active = min(total, sm)
    base, remainder = divmod(total, sm)
    row_ends = set(accumulate(splits))
    starts = (i * base + min(i, remainder) for i in range(1, active))
    q_tiles = sum(n > 0 for n in lengths) + sum(start not in row_ends for start in starts)
    kernel, grid, cluster = dispatch(len(past), visible)
    return dict(visible=visible, candidates=lengths, selected=[min(n, TOPK) for n in lengths], scan_grid=[sm, 1, 1],
                splits=total, max_splits_per_cta=ceil(total / sm), active_scan_ctas=active, query_tiles=q_tiles,
                logical_tensor_flops=2 * sum(lengths) * 64 * 128,
                issued_tensor_flops=2 * total * scan_model.SPLIT * 128 * 128,
                topk_kernel=kernel, selector_grid=grid, selector_cluster=cluster)


def payload(g):
    lengths = g["candidates"]
    pages = sum(ceil(n / PAGE) for n in lengths)
    return dict(unique_index_cache_bytes=pages * PAGE_BYTES,
                requested_index_cache_bytes=g["splits"] * (scan_model.SPLIT // PAGE) * PAGE_BYTES,
                page_table_bytes=pages * 4, q_weight_bytes=g["query_tiles"] * 128 * (128 + 4),
                logits_valid_bytes=sum(lengths) * 4, logits_tile_bytes=g["splits"] * scan_model.SPLIT * 4,
                index_output_bytes=len(lengths) * TOPK * 4, selector_score_bytes=sum(n for n in lengths if n > TOPK) * 4)


def scan_terms(g, hardware, shared, cache):
    work = payload(g)
    profile = shared["scan"]
    f = scan_model.cache_miss_fraction(work, hardware, profile, "cold" if cache == "cold" else "warm")
    traffic = scan_model.scan_traffic(work, f, profile)
    active = max(1, g["active_scan_ctas"])
    l2 = stream_rate(hardware, "l2", PAGE_BYTES, active)
    hbm = stream_rate(hardware, "hbm", PAGE_BYTES, active)
    services = dict(tensor_reduce=max(0, g["max_splits_per_cta"] - 1) * profile["split_service_us"],
                    l2=traffic["scan_l2_bytes"] * profile["l2_exposed_fraction"] / l2,
                    hbm=traffic["scan_hbm_bytes"] / (hbm * profile["hbm_rate_ratio"]))
    ready = f * profile["cold_first_split_us"] if g["splits"] else 0.
    return dict(work, **traffic), services, ready


def selector_terms(g):
    longest = max(g["candidates"])
    search = float(longest > TOPK)
    if g["topk_kernel"] == "cooperative":
        hist = COOPERATIVE_HISTOGRAM_LIMIT
        return (1., search, max(0, min(longest, hist) - TOPK) / hist,
                float(longest > hist), max(0, longest - hist) / (hist * g["selector_cluster"]))
    # All accepted rows are below the sampled kernel's device-side cutoff.
    # Large rows in the persistent path can exceed the filtered pass's hot working set.
    return (1., search, max(0, longest - TOPK) / 16384, max(0, longest - 32768) / 16384)


def selector_group(kernel):
    return "cooperative" if kernel == "cooperative" else "persistent"


def load_profile(hardware, shared, path=None):
    p = read_profile(PROFILE, path)
    if (p.get("kind"), p.get("base_id"), p.get("shared_scan_id")) != (
            "b200_v4_csa_indexer", hardware["id"], shared["id"]):
        raise ValueError("incompatible CSA resource profile")
    return p


def estimate(case, hardware, shared, profile, *, trace=False):
    g = geometry(case.past, hardware["inventory"]["sm_count"])
    work, scan, ready = scan_terms(g, hardware, shared, case.cache)
    clear = profile["buffer_clear_us"]
    setup = shared["scan"]["launch_us"] if g["splits"] else profile["empty_scan_us"]
    topk = sum(a * b for a, b in zip(selector_terms(g), profile["selector"][selector_group(g["topk_kernel"])], strict=True))
    build = ("clear", "setup", "tensor_reduce", "l2", "hbm", "topk")
    ops = (
        PhysicalOp("clear", "clear_local_ids", "clear", ResourceDemand("clear", clear, "us")),
        PhysicalOp("setup", "scan_setup_and_first_read", "scan", ResourceDemand("setup", setup + ready, "us"), ("clear",)),
        *(PhysicalOp(k, k, "scan", ResourceDemand(k, us, "us"), ("setup",)) for k, us in scan.items()),
        PhysicalOp("topk", g["topk_kernel"], "topk", ResourceDemand("topk", topk, "us"), tuple(scan)),
    )
    groups = tuple(Workgroup(k, k) for k in ("clear", "scan", "topk"))
    result = solve(KernelPlan("v4_csa_indexer", tuple(Resource(k, "us") for k in build), groups, ops))
    scan_us = result.intervals["topk"].start_us - clear
    prediction = dict(status="estimated", family="deepseek_v4", variant="csa", boundary="indexer", phase="decode",
                      latency_us=result.makespan_us, service_us=dict(clear=clear, scan=scan_us, topk=topk),
                      geometry=g, traffic=work, cache_assumption=case.cache,
                      launch=dict(clear=[ceil(len(case.past) / 2), 1, 1], scan=g["scan_grid"], topk=g["selector_grid"]),
                      scan_critical_service=max(scan, key=scan.get) if g["splits"] else "launch",
                      index_k_dtype="fp8_e4m3", logits_dtype="fp32", profile_id=profile["id"],
                      hardware_profile_id=hardware["id"], shared_scan_profile_id=shared["id"])
    if trace:
        prediction["trace"] = [dict(stage=n.label, workgroup=n.workgroup, **asdict(result.intervals[n.id])) for n in ops]
    return prediction


def predict(spec, hardware, shared, profile, *, trace=False):
    try:
        case = shape(spec)
    except (KeyError, TypeError, ValueError) as exc:
        return dict(status="unsupported", reason=str(exc))
    kernel, _, _ = dispatch(len(case.past), [p + 1 for p in case.past])
    if kernel not in profile.get("verified_kernels", ()):
        return dict(status="unsupported", reason="the CSA selector has no passing validation")
    return estimate(case, hardware, shared, profile, trace=trace)
