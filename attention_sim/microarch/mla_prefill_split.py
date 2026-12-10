"""Uniform SM100 FA4 dynamic split metadata and three-stage device service."""

from math import ceil


def work(b, h, q, k, reserved, sm):
    # FlashPrepareScheduler counts 128-row MMA tiles before Q staging.
    nk = ceil(k / 64)
    m = ceil(q / 128)
    blocks_per_sm = max(1, int(b * m * nk * max(sm / 128 + 0.001, 1.1) * h / sm))
    active = 1 if b > 31 * 32 else min(reserved, ceil(nk / blocks_per_sm))
    # The forward CTA itself consumes two query stages and uses a bottom-right mask.
    depths = [
        max(0, min(nk, ceil((end + k - q) / 64)))
        for end in range(256, ceil(q / 256) * 256 + 1, 256)
    ]
    total = b * h * sum(depths)
    longest = ceil(max(depths) / active)
    grid_x = min(sm, ((b * q + b * 255) // 256) * h * reserved)
    rows = b * h * q
    return dict(
        active_splits=active,
        active_workers=b * h * len(depths) * active,
        max_serial_tiles=longest,
        causal_k_tiles=total,
        service_depth=max(longest, total / grid_x),
        partial_write_bytes=rows * active * 129 * 4,
        partial_read_bytes=rows * active * 129 * 4,
        output_bytes=rows * 128 * 2,
    )


def estimate(profile, w):
    f, c = profile["forward"], profile["combine"]
    forward = (
        f["startup_us"]
        + w["service_depth"] * f["kv_tile_us"]
        + w["partial_write_bytes"] / 1e6 * f["partial_write_us_per_mb"]
    )
    combine = (
        c["startup_us"]
        + w["output_bytes"] / 1e6 * c["output_us_per_mb"]
        + w["partial_read_bytes"] / 1e6 * c["partial_read_us_per_mb"]
    )
    return dict(
        scheduler_prepare=profile["prepare_us"],
        split_forward=forward,
        split_merge=combine,
    )
