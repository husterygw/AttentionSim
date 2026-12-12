"""B200 V4.1 default dense indexer and cross-layer selected-index reuse."""

from dataclasses import dataclass
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.paths.dsa import decode_indexer as dsa_indexer
from attention_sim.problem import integer

PROFILE = "v41_indexer_resource.json"
BLOCK, KEEP, TOPK, HEADS = 8, 2048, 512, 32
CAPACITY, SPLIT, KEY = 24576, 256, 132
STAGES = ("clear", "scan", "publish_candidates", "mask_candidates", "topk")


@dataclass(frozen=True)
class Indexer:
    ratio: int
    mode: str
    lengths: tuple[int, ...]
    candidates: tuple[tuple[int, ...], ...]
    selected: tuple[tuple[int, ...], ...]


def local_ids(values, limit, capacity):
    if not isinstance(values, (tuple, list)) or len(values) > capacity:
        raise ValueError("invalid length for candidate blocks or selected IDs")
    ids = tuple(integer(v, "local ID", -1) for v in values)
    valid = tuple(v for v in ids if v != -1)
    if ids != valid + (-1,)*(len(ids)-len(valid)) or len(set(valid)) != len(valid) or any(v >= limit for v in valid):
        raise ValueError("local IDs must be distinct, visible and only tail-padded")
    return valid


def shape(spec):
    if (spec.get("family"), spec.get("boundary"), spec.get("phase", "decode"), spec.get("device", "b200"),
        spec.get("target_spec", "b200"), spec.get("index_cache_dtype", "fp8_e4m3"),
        spec.get("execution", "prepared"), spec.get("cache", "hot")) != (
        "deepseek_v41", "indexer", "decode", "b200", "b200", "fp8_e4m3", "prepared", "hot"
    ):
        raise ValueError("requires prepared hot B200 V4.1 single-token decode indexer")
    ratio, mode = spec["compress_ratio"], spec["mode"]
    if type(ratio) is not int or ratio not in (1, 2) or mode not in ("full", "reindex", "reuse"):
        raise ValueError("expected C1/C2 full or reuse, or C1 reindex")
    if mode == "reindex" and ratio != 1:
        raise ValueError("the native candidate source and reindex layers use C1")
    if (spec.get("capture_max_length", CAPACITY), spec.get("index_heads", HEADS), spec.get("topk", TOPK),
        spec.get("candidate_block_size", BLOCK), spec.get("candidate_topk_blocks", KEEP)) != (
        CAPACITY, HEADS, TOPK, BLOCK, KEEP
    ):
        raise ValueError("requires the audited 32-head indexer and native candidate configuration")
    requests = spec["requests"]
    if not isinstance(requests, (tuple, list)) or not 1 <= len(requests) <= 32:
        raise ValueError("expected one to 32 decode requests")
    names, lengths, candidates, selected = set(), [], [], []
    for row in requests:
        name = row["id"]
        visible = integer(row["past_tokens"], "past_tokens", 0) + 1
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("request IDs must be distinct nonempty strings")
        if visible > CAPACITY or integer(row.get("query_tokens", 1), "query_tokens") != 1:
            raise ValueError("expected one new token and visible length ≤24576")
        names.add(name)
        n = visible//ratio
        lengths.append(n)
        blocks = local_ids(row["candidate_blocks"], ceil(n/BLOCK), KEEP) if mode == "reindex" else ()
        if mode == "reindex" and (len(blocks) != min(ceil(n/BLOCK), KEEP) or (n and (n-1)//BLOCK not in blocks)):
            raise ValueError("expected the published candidate set including the newest block")
        candidates.append(blocks)
        ids = local_ids(row["selected_indices"], n, TOPK) if mode == "reuse" else ()
        if mode == "reuse" and len(ids) != min(n, TOPK):
            raise ValueError("Reuse requires the complete published Top-K")
        selected.append(ids)
    return Indexer(ratio, mode, tuple(lengths), tuple(candidates), tuple(selected))


def geometry(case, hw, layout):
    lengths = case.lengths
    b, longest = len(lengths), max(lengths)
    if case.mode == "reuse":
        return dict(batch=b, compressed_visible=lengths, selected=tuple(map(len, case.selected)),
                    index_scan_requested_bytes=0, logits_workspace_bytes=0, tensor_flops=0,
                    index_reference_bytes=4*b*TOPK)
    width, page = CAPACITY//case.ratio, layout["shape"][0]
    sm = hw["inventory"]["sm_count"]
    splits = sum(ceil(n/SPLIT) for n in lengths)
    active = max(1, min(splits, sm))
    kernel_grid, cluster = dsa_indexer.selection_launch(b, longest)
    pages = sum(ceil(n/page) for n in lengths)
    scan_bytes = splits*SPLIT*(KEY+4) + pages*4 + b*HEADS*(128+4)
    eligible = (tuple(sum(min(BLOCK, n-j*BLOCK) for j in blocks) for n, blocks in zip(lengths, case.candidates, strict=True))
                if case.mode == "reindex" else lengths)
    counts = tuple(min(n, TOPK) for n in eligible)
    workspace_blocks = ceil(width/BLOCK)
    candidate_workspace = 0
    if case.ratio == 1:
        # Full materializes FP32 block scores plus PyTorch's selected
        # values and int64 positions. Reindex materializes uint8 flags.
        candidate_workspace = (workspace_blocks*4 + min(KEEP, workspace_blocks)*12
                               if case.mode == "full" else workspace_blocks+1)*b
    return dict(batch=b, compressed_visible=lengths, selected=counts, eligible=eligible, logits_width=width,
                candidate_capacity=KEEP if case.ratio == 1 else 0, active_scan_ctas=active,
                scan_splits=splits, scan_waves=ceil(splits/sm),
                tensor_flops=2*sum(lengths)*HEADS*128, index_key_bytes=pages*page*KEY,
                index_scan_requested_bytes=scan_bytes, scan_l2_us=scan_bytes/stream_rate(hw, "l2", page*KEY, active),
                logits_workspace_bytes=b*width*4, candidate_workspace_bytes=candidate_workspace,
                topk_grid=kernel_grid, topk_cluster=cluster)


def features(g):
    b, n = g["batch"], max(g["compressed_visible"])
    return dict(
        clear=(1.,),
        scan=(1., max(0, g["scan_waves"]-1), g["scan_l2_us"]),
        publish_candidates=(1., b/32.),
        mask_candidates=(1., b/32.),
        topk=(1., float(n > TOPK), max(0, min(n, 16384)-TOPK)/16384,
              float(n > 16384), max(0, n-16384)/(16384*g["topk_cluster"])),
    )


def route(case):
    return "reuse" if case.mode == "reuse" else f"c{case.ratio}_{case.mode}"


def estimate(case, hw, profile, *, trace=False):
    name = route(case)
    g = geometry(case, hw, profile["layouts"][str(case.ratio)])
    service, timeline = {}, []
    t = 0.
    if name != "reuse":
        active = ("clear", "scan", "topk")
        if case.ratio == 1:
            candidate = "publish_candidates" if case.mode == "full" else "mask_candidates"
            active = ("clear", "scan", candidate, "topk")
        work = features(g)
        for stage in active:
            us = sum(x*y for x, y in zip(work[stage], profile["stages"][stage], strict=True))
            service[stage] = us
            timeline.append(dict(stage=stage, start_us=t, end_us=t+us))
            t += us
    result = dict(status="estimated", family="deepseek_v41", boundary="indexer", phase="decode", route=name,
                  latency_us=t, service_us=service, geometry=g, profile_id=profile["id"],
                  index_cache_dtype="fp8_e4m3", hardware_profile_id=hw["id"])
    if name == "reuse":
        result["selected_indices"] = case.selected
    if trace:
        result["trace"] = timeline
    return result


def predict(spec, hw, *, trace=False):
    try:
        case = shape(spec)
        profile = read_profile(PROFILE)
        if (profile["kind"], profile["base_id"]) != ("b200_v41_dense_indexer", hw["id"]):
            raise ValueError("incompatible V4.1 indexer profile")
        if route(case) not in profile["verified_routes"]:
            raise ValueError("the native indexer route has no passing independent validation")
    except (KeyError, TypeError, ValueError, FileNotFoundError) as error:
        return dict(status="unsupported", reason=str(error))
    return estimate(case, hw, profile, trace=trace)
