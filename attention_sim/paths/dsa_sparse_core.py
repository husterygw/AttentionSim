"""Prepared BF16 sparse core with a fixed logical selection and concrete page map."""

from math import ceil
import numpy as np
from attention_sim.hardware.loader import load, read_profile
from attention_sim.problem import integer

HEADS = (8, 16, 32, 64, 128)


def geometry(spec):
    defaults = dict(
        family="dsa",
        boundary="sparse_core",
        layout="paged",
        page_size=64,
        cache_dtype="bf16",
        top_k=2048,
    )
    if set(spec) - defaults.keys() - {"requests", "q_heads"} or any(
        spec.get(k, v) != v for k, v in defaults.items()
    ):
        raise ValueError(
            "expected B200 paged BF16 DSA sparse_core, page_size=64, top_k capacity=2048"
        )
    h = integer(spec["q_heads"], "q_heads")
    batch = len(spec["requests"])
    if not batch:
        raise ValueError("empty sparse batch")
    dimensions = set()
    names = set()
    physical_pages = set()
    coords = []
    for req in spec["requests"]:
        if (
            set(req)
            != {"id", "past_tokens", "query_tokens", "selected_ids", "page_table"}
            or integer(req["query_tokens"], "query_tokens") != 1
            or not isinstance(req["id"], str)
            or not req["id"]
            or req["id"] in names
        ):
            raise ValueError(
                "expected unique requests with one query token and an explicit selection and page table"
            )
        names.add(req["id"])
        n = integer(req["past_tokens"], "past_tokens", 0) + 1
        table = np.asarray(req["page_table"])
        ids = np.asarray(req["selected_ids"])
        if (
            table.ndim != 1
            or table.dtype.kind not in "iu"
            or table.size != ceil(n / 64)
            or np.any(table < 0)
            or np.any(table >= (2**31 // 64))
        ):
            raise ValueError("invalid physical page table")
        pages = set(table.tolist())
        if len(pages) != table.size or pages & physical_pages:
            raise ValueError("profile requires private pages")
        physical_pages.update(pages)
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < ids.size <= 2048:
            raise ValueError("expected up to 2048 integer logical IDs")
        pad = np.flatnonzero(ids == -1)
        if pad.size:
            if np.any(ids[pad[0] :] != -1):
                raise ValueError("invalid IDs must form a -1 suffix")
            ids = ids[: pad[0]]
        if (
            not ids.size
            or np.any(ids < 0)
            or np.any(ids >= n)
            or np.unique(ids).size != ids.size
        ):
            raise ValueError(
                "selection contains missing, duplicate or invisible logical tokens"
            )
        dimensions.add((n, ids.size))
        coords.append(table[ids // 64] * 64 + ids % 64)
    if len(dimensions) != 1:
        raise ValueError(
            "validated sparse decode requires uniform lengths and selected counts"
        )
    n, k = dimensions.pop()
    return batch, h, n, k, features(np.asarray(coords))


def features(slots):
    # Spacing in native row order also distinguishes permuted pages from sequential pages.
    b, k = slots.shape
    pages = np.mean([np.unique(row // 64).size for row in slots])
    delta = np.abs(np.diff(slots.astype(np.int64), axis=1))
    return [
        float(np.log2(pages)),
        float(np.mean(delta == 1)) if k > 1 else 0.0,
        float(np.log2(1 + delta).mean()) if k > 1 else 0.0,
        float(np.log2(1 + np.ptp(slots, axis=1)).mean()),
    ]


def _bounds(axis, x):
    low = max((v for v in axis if v <= x), default=min(axis))
    high = min((v for v in axis if v >= x), default=max(axis))
    if low == high:
        return [(low, 1.0)]
    f = (x - low) / (high - low)
    return [(low, 1 - f), (high, f)]


def interpolate(grid, b, k, feature):
    total = 0.0
    for batch, wb in _bounds(list(map(int, grid)), b):
        by_count = grid[str(batch)]
        for count, wk in _bounds(list(map(int, by_count)), k):
            points = np.asarray(by_count[str(count)])
            # Compare density and span relative to selected work at adjacent count anchors.
            target = np.array(feature)
            target[[0, 3]] += np.log2(count / k)
            dist = np.linalg.norm((points[:, :4] - target) * [1, 2, 1, 0.45], axis=1)
            best = np.argsort(dist)[:3]
            weights = 1 / np.maximum(dist[best], 0.025) ** 2
            total += wb * wk * np.average(points[best, 4], weights=weights)
    return float(total)


def predict(spec, base_path=None, profile_path=None):
    b, h, n, k, feature = geometry(spec)
    capacity = b > 32
    supported_size = (b <= 128 and k == 2048 and n <= 32768) if capacity else n <= 65536
    if h not in HEADS or not supported_size:
        return dict(
            status="unsupported",
            boundary="sparse_core",
            reason="requires H=8/16/32/64/128; B<=32 with N<=65536 or B=33..128 with K=2048 and N<=32768",
        )
    p = read_profile(
        "dsa_sparse_capacity.json" if capacity else "dsa_sparse_core.json", profile_path
    )
    if p["kind"] != "bf16_sparse_core" or p["base_id"] != load(base_path)["id"]:
        raise ValueError("incompatible B200 AB18 profile")
    backend = p["backends"][str(h)]
    fused = interpolate(p["attention_us"][str(h)], b, k, feature)
    gather = interpolate(p["gather_us"], b, k, feature)
    convert = float(
        np.interp(b, *zip(*sorted((int(x), y) for x, y in p["map_us"].items())))
    )
    return dict(
        status="estimated",
        family="dsa",
        boundary="sparse_core",
        backend=backend,
        latency_us=convert + fused,
        service_us=dict(index_mapping=convert, fused_attention=fused),
        independent_gather_us=gather,
        profile_id=p["id"],
        geometry=dict(
            batch=b,
            heads=h,
            visible_per_request=n,
            selected_per_request=k,
            unique_pages=round(b * 2 ** feature[0]),
            selected_payload_bytes=b * k * 576 * 2,
            adjacent_slot_fraction=feature[1],
            output_shape=[b, h, 512],
        ),
    )
