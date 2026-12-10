"""SM100 FA4 varlen scheduler for causal first prompts with 192/128 dimensions."""

from math import ceil


def schedule(b, h, q, sm):
    stages = 1 if q <= 128 else 2
    m = 128 * stages
    blocks = ceil(q / m)
    n = 128
    splits = 1
    if ceil(q / n) >= 64 and sm // (b * h * blocks) > 1:
        n = 64
        splits = min(128, ceil(q / n), sm // (b * h * blocks))
    # BlockInfo bounds each query tile by its final visible causal key.
    final_depth = ceil(q / n)
    # Every preceding query block is full and m is a multiple of n.
    k_tiles = (blocks - 1) * blocks // 2 * (m // n) + final_depth
    varlen_grid = ((b * q + b * (m - 1)) // m) * h
    prepare_grid = combine_grid = None
    if splits > 1:
        mode = "dynamic_persistent"
        grid = [min(sm, varlen_grid * splits), 1, 1]
        prepare_grid = [ceil(b / (31 * 32)), 1, 1]
        # Varlen combine processes eight token-head rows per CTA.
        combine_grid = [(b * q * h + b * 7) // 8, 1, 1]
    elif blocks == 1:
        mode = "static_persistent"
        grid = [min(sm, b * h), 1, 1]
    else:
        mode = "single_tile_varlen"
        grid = [varlen_grid, 1, 1]
    workers = b * h * blocks * splits
    return dict(
        status="source_derived",
        q_tile=128,
        q_stages=stages,
        token_tile=n,
        splits=splits,
        workers=workers,
        grid=grid,
        mode=mode,
        prepare_grid=prepare_grid,
        combine_grid=combine_grid,
        causal_k_tiles=k_tiles * b * h,
        max_serial_tiles=ceil(final_depth / splits),
        query_blocks_per_head=blocks,
    )
