"""Logical visibility and physical tile traversal. Bytes refer to BF16 payload."""

from .physical import Tile
from attention_sim.paths.sm100.fixed import tile_shape
from attention_sim.geometry.dense import unique_tokens
from math import ceil


def lower(p):
    bq, bk = tile_shape(p.route)
    tiles = []
    pairs = requested = issued = workspace = 0
    pages = {}
    qbytes = obytes = metadata = 0
    for r in p.requests:
        kvlen = r.past + r.query
        qbytes += 2 * r.query * p.heads * p.dim
        obytes += 2 * r.query * p.heads * p.value_dim
        if p.splits > 1:
            workspace += p.splits * r.query * p.heads * (p.value_dim + 1) * 4
        for row in range(r.query):
            lo, hi = p.visible(r, row)
            pairs += (hi - lo) * p.heads
        valid_lo, _ = p.visible(r, 0)
        for i, key in enumerate(r.pages):
            # Same physical page id means shared immutable KV content. Union
            # intervals, including partial windows at either end.
            lo, hi = (
                max(0, valid_lo - i * p.page_size),
                min(p.page_size, kvlen - i * p.page_size),
            )
            if lo < hi:
                pages.setdefault(key, []).append((lo, hi))
        ng = p.kv_heads if p.route == "decode" else p.heads
        for q0 in range(0, r.query, bq):
            qn = min(bq, r.query - q0)
            lo, _ = p.visible(r, q0)
            _, hi = p.visible(r, q0 + qn - 1)
            first, last = lo // bk, ceil(hi / bk)
            for split in range(p.splits):
                a = first + (last - first) * split // p.splits
                z = first + (last - first) * (split + 1) // p.splits
                if z == a:
                    continue
                useful = max(0, min(kvlen, z * bk) - a * bk)
                for head in range(ng):
                    kv = (
                        head if p.route == "decode" else head // (p.heads // p.kv_heads)
                    )
                    tiles.append(
                        Tile(
                            r.name, head, kv, q0, a * bk, min(kvlen, z * bk), z - a, qn
                        )
                    )
                requested += ng * useful * 2 * (p.dim + p.value_dim)
                issued += ng * (z - a) * 2 * bq * bk * (p.dim + p.value_dim)
                if p.layout == "paged":
                    metadata += (
                        ng
                        * (
                            ceil(min(kvlen, z * bk) / p.page_size)
                            - (a * bk) // p.page_size
                        )
                        * 4
                    )
    state = unique_tokens(pages)
    return tiles, dict(
        valid_pairs=pairs,
        logical_flops=2 * pairs * (p.dim + p.value_dim),
        issued_flops=issued,
        kv_requested_bytes=requested,
        visible_unique_kv_bytes=state * p.kv_heads * 2 * (p.dim + p.value_dim),
        allocated_kv_bytes=len({k for r in p.requests for k in r.pages})
        * p.page_size
        * p.kv_heads
        * 2
        * (p.dim + p.value_dim)
        if p.layout == "paged"
        else sum(r.past + r.query for r in p.requests)
        * p.kv_heads
        * 2
        * (p.dim + p.value_dim),
        query_bytes=qbytes,
        output_bytes=obytes,
        page_table_request_bytes=metadata,
        partial_workspace_bytes=workspace,
        ctas=len(tiles),
    )
