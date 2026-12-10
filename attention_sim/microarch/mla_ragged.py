"""Issued work for the SM100 E4M3 Q256/K128 causal separate-QKV cubin."""

from math import ceil
from heapq import heapreplace


def work(b, h, q, k, sm):
    blocks = ceil(q / 256)
    groups = b * h
    depths = [ceil(min(k, k - q + min(q, 256 * (j + 1))) / 128) for j in range(blocks)]
    workers = groups * blocks
    # x (Q blocks) varies fastest in the observed CUDA grid. Approximate
    # work-conserving assignment to SMs, with a fixed per-CTA setup unit.
    lanes = [0] * sm
    for _ in range(groups):
        for d in depths:
            heapreplace(lanes, lanes[0] + 1 + d)
    steps = groups * sum(depths)
    mean = (workers + steps) / sm
    features = dict(
        startup=1.0,
        waves=ceil(workers / sm),
        fill=min(1.0, workers / sm),
        steady_k_tiles=steps / sm,
        drain=max(lanes) - mean,
        payload_mb=b * h * (q * (192 + 256) + k * (192 + 128)) / 1e6,
    )
    return dict(
        grid=[blocks, h, b],
        workers=workers,
        q_tile=256,
        kv_tile=128,
        issued_kv_tiles=steps,
        max_depth=max(depths),
        splits=1,
    ), features


def group(q):
    return "one_q_tile" if q <= 256 else "multiple_q_tiles"
