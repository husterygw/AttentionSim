"""Private, page-aligned history workspace on one GPU (lengths in tokens)."""

from math import ceil


def history_chunks(batch, past, workspace, page_size=64):
    if min(past, batch) < 1 or workspace < page_size or workspace % page_size:
        raise ValueError("expected nonempty history and page-aligned workspace")
    chunks = []
    request = start = 0
    while request < batch:
        first = request
        starts, lengths = [], []
        free = workspace
        while request < batch and free:
            remaining = past - start
            length = remaining if remaining <= free else free // page_size * page_size
            if not length:
                break
            starts.append(start)
            lengths.append(length)
            free -= length
            if length == remaining:
                start = 0
                request += 1
            else:
                start += length
                break
        chunks.append(dict(first=first, starts=starts, lengths=lengths))
    return chunks


def rectangle(h, q, lengths, sm):
    tile_q = 128 if q <= 128 else 256
    blocks = ceil(q / tile_q)
    workers = len(lengths) * h * blocks
    max_k = max(lengths)
    split = 1
    if ceil(max_k / 128) >= 64:
        split = max(1, min(128, ceil(max_k / 64), sm // workers))
    tile_k = 64 if split > 1 else 128
    depths = [ceil(n / tile_k) for n in lengths]
    blocks_per_sm = max(
        1,
        int(
            len(lengths)
            * ceil(q / 128)
            * max(depths)
            * max(sm / 128 + 0.001, 1.1)
            * h
            / sm
        ),
    )
    active = [min(split, ceil(d / blocks_per_sm)) for d in depths]
    units = h * blocks * sum(depths)
    serial = max(ceil(d / a) for d, a in zip(depths, active))
    grid = (
        min(sm, workers)
        if split == 1 and blocks == 1
        else ((len(lengths) * (q + tile_q - 1)) // tile_q) * h
    )
    if split > 1:
        grid = min(sm, grid * split)
    return dict(
        workers=workers,
        reserved_splits=split,
        active_splits=active,
        grid_x=grid,
        q_tile=tile_q,
        k_tile=tile_k,
        issued_tiles=units,
        depth=max(serial, units / sm),
    )
