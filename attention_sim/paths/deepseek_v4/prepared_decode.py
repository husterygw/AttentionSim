"""B200 DeepSeek V4-Flash single-token SWA and C128A with prepared indices."""

from math import ceil
from attention_sim.hardware.loader import load, read_profile
from attention_sim.problem import integer


def shape(spec):
    fixed = {
        "family": "deepseek_v4",
        "boundary": "core",
        "layout": "paged",
        "page_size": 64,
        "q_heads": 64,
        "window": 128,
        "cache_dtype": "fp8_ds_mla",
        "cache": "hot",
    }
    if set(spec) - fixed.keys() - {"variant", "requests"} or any(
        spec.get(k, v) != v for k, v in fixed.items()
    ):
        raise ValueError(
            "expected B200 V4-Flash 64-head BF16 decode and hot packed FP8 cache"
        )
    variant = spec.get("variant")
    if variant not in ("swa", "hca"):
        raise ValueError("variant must be swa or hca")
    past = []
    ids = set()
    for r in spec["requests"]:
        if (
            set(r) - {"id", "past_tokens", "query_tokens"}
            or integer(r.get("query_tokens", 1), "query_tokens") != 1
        ):
            raise ValueError("expected one decode token per request")
        name = r.get("id")
        if not isinstance(name, str) or not name or name in ids:
            raise ValueError("expected distinct request IDs")
        ids.add(name)
        past.append(integer(r["past_tokens"], "past_tokens", 0))
    if not past:
        raise ValueError("empty decode batch")
    return variant, past


def partition(blocks, width, sm):
    # FlashMLA head64 uses 64-entry tiles and charges five tile credits per
    # request fragment. The dispatch decision uses padded index-buffer capacity.
    if 128 + width <= 640:
        return max(blocks) * ceil(len(blocks) / sm), [1] * len(blocks), "direct"
    budget = ceil(sum(n + 5 for n in blocks) / sm) + 5
    splits = [0] * len(blocks)
    i = offset = longest = 0
    while i < len(blocks):
        left = budget
        work = 0
        while left > 5 and i < len(blocks):
            n = min(blocks[i] - offset, left - 5)
            splits[i] += 1
            offset += n
            work += n
            left -= n + 5
            if offset == blocks[i]:
                i += 1
                offset = 0
        longest = max(longest, work)
    return longest, splits, "split"


def demands(raw, extra, width, sm, rates):
    blocks = [ceil(a / 64) + ceil(e / 64) for a, e in zip(raw, extra)]
    critical, splits, route = partition(blocks, width, sm)
    # Independent packed-page probes give the relative service demand of reads
    # from the two pools. The native kernel also expands KV and executes QK/PV.
    memory = 584 * (sum(raw) / rates["swa"] + sum(extra) / rates["hca"])
    parts = sum(s for s in splits if s > 1)
    main = [1.0, critical, sum(blocks) / sm, memory, len(raw) / sm]
    merge = [1.0, max(splits) - 1, parts / sm, len(raw) / sm]
    return route, splits, main, merge


def predict(spec, base_path=None, profile_path=None):
    variant, past = shape(spec)
    if len(past) > 128 or max(past) >= 1048576:
        return {
            "status": "unsupported",
            "boundary": "core",
            "reason": "B200 profile covers batch 1–128 and visible length up to 1048576",
        }
    base = load(base_path)
    p = read_profile("v4_decode.json", profile_path)
    if p.get("kind") != "v4_decode_head64" or p["base_id"] != base["id"]:
        raise ValueError("incompatible V4 decode profile")
    raw = [min(n + 1, 128) for n in past]
    extra = [(n + 1) // 128 if variant == "hca" else 0 for n in past]
    width = (
        max(128, 1 << (max(1, max(extra)) - 1).bit_length()) if variant == "hca" else 0
    )
    route, splits, main, merge = demands(
        raw, extra, width, base["sm"], p["packed_bytes_per_us"]
    )

    def service(x, w):
        return sum(i * j for i, j in zip(x, w, strict=True))

    main_us = service(main, p[route])
    merge_us = service(merge, p["merge"]) if route == "split" else 0.0
    count = sum(raw) + sum(extra)
    raw_pages = sum((n // 64) - ((n + 1 - r) // 64) + 1 for n, r in zip(past, raw))
    comp_pages = sum(ceil(e / 2) for e in extra)
    return {
        "status": "estimated",
        "boundary": "core",
        "profile_id": p["id"],
        "backend": "FLASHMLA_SPARSE_DSV4",
        "variant": variant,
        "route": route,
        "core_us": main_us + merge_us,
        "latency_us": main_us + merge_us,
        "service_us": {"sparse_attention": main_us, "combine": merge_us},
        "window_entries": raw,
        "committed_entries": extra,
        "head_entry_pairs": 64 * count,
        "qk_pv_flops": 4 * 512 * 64 * count,
        "sink_terms": 64 * len(past),
        "data_scale_payload_bytes": 584 * count,
        "valid_index_bytes": 4 * count,
        "swa_pages_touched": raw_pages,
        "compressed_pages_touched": comp_pages,
        "touched_page_storage_bytes": raw_pages * ceil(64 * 584 / 576) * 576
        + comp_pages * ceil(2 * 584 / 576) * 576,
        "index_capacity_per_request": 128 + width,
        "splits_per_request": splits,
        "critical_tiles": main[1],
        "packed_read_service_us": main[3],
    }
