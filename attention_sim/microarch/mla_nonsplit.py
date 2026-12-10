"""Work issued by B200 static-persistent and single-tile varlen FA4 schedules."""

from heapq import heapreplace
from math import ceil


def static_features(b, h, q, k, sm):
    workers = b * h
    # The longest-lived CTA owns one more tile when the final wave is partial.
    full, tail = divmod(workers, sm)
    first = min(1, workers / sm)
    following = max(0, full - 1)
    tail_fraction = tail / sm if full else 0
    return dict(
        startup=1.0,
        first_fill=first,
        full_waves=following,
        partial_wave=float(bool(tail) and bool(full)),
        tail_fill=tail_fraction,
        operand_mb=b * h * ((192 + 128) * q + (192 + 128) * k) * 2 / 1e6,
    )


def varlen_features(b, h, q, k, sm):
    blocks = ceil(q / 256)
    depths = [
        max(0, min(ceil(k / 128), ceil((j * 256 + k - q) / 128)))
        for j in range(1, blocks + 1)
    ]
    # FA4 SingleTileVarlen uses descending causal block index inside each head section.
    capacity = (50 * 1024**2) // (128 * (192 + 128) * 2)
    group = min(h, next((g for g in (16, 8, 4, 2) if 2 * blocks * g <= capacity), 1))
    lanes = [0] * sm
    for _ in range(b):
        for head in range(0, h, group):
            count = min(group, h - head)
            for depth in reversed(depths):
                for _ in range(count):
                    heapreplace(lanes, lanes[0] + depth + 1)
    waves = ceil(b * h * blocks / sm)
    balanced = b * h * sum(d + 1 for d in depths) / sm
    return dict(
        startup=1.0,
        waves=waves,
        balanced_tile_units=balanced,
        drain_tile_units=max(lanes) - balanced,
        operand_mb=b * h * ((192 + 128) * q + (192 + 128) * k) * 2 / 1e6,
    )


def estimate(b, h, q, sm, profile):
    if q <= 256:
        mode = "static_1" if q <= 128 else "static_2"
        work = static_features(b, h, q, q, sm)
    else:
        mode = "varlen"
        work = varlen_features(b, h, q, q, sm)
    terms = {
        name: work[name] * weight
        for name, weight in profile["coefficients"][mode].items()
    }
    return sum(terms.values()), work
