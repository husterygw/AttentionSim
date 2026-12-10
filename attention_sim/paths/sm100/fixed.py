"""B200 fixed CUTLASS tile geometry and paged SIMT dispatch."""


def tile_shape(route):
    return (128, 64) if route == "decode" else (256, 128)


def requires_paged_simt(p):
    return (
        p.layout == "paged"
        or p.window is not None
        or p.splits != 1
        or len({(r.query, r.past) for r in p.requests}) > 1
        or p.dim != 128
        or p.value_dim != 128
        or (p.route == "decode" and p.heads // p.kv_heads > 32)
    )
