"""Work issued by the noncausal E4M3 Q256/K128 kernel and its data preparation."""

from math import ceil


def rectangle(h, q, lengths, sm):
    blocks = ceil(q / 256)
    depths = [ceil(k / 128) for k in lengths]
    workers = blocks * h * len(lengths)
    tiles = blocks * h * sum(depths)
    # Ragged rectangles may end with a short continuation. Full waves and the
    # longest CTA both bound completion time on the SM array.
    return dict(
        grid=[blocks, h, len(lengths)],
        q_tile=256,
        kv_tile=128,
        workers=workers,
        waves=ceil(workers / sm),
        issued_kv_tiles=tiles,
        max_depth=max(depths),
    )


def features(stage, h, q, lengths, sm):
    n = sum(lengths)
    if stage == "history":
        sched = rectangle(h, q, lengths, sm)
        return dict(
            startup=1.0,
            waves=sched["waves"],
            critical_tiles=max(sched["max_depth"], sched["issued_kv_tiles"] / sm),
            wave_tail=max(
                0, sched["waves"] * sched["max_depth"] - sched["issued_kv_tiles"] / sm
            ),
            kv_mb=n * h * 320 / 1e6,
            rows_mb=len(lengths) * h * q * 256 / 1e6,
        )
    if stage == "fp8_concat":
        return dict(
            start=float(h != 128),
            fused=float(h == 128),
            unfused_mb=(h != 128) * n * h * 192 / 1e6,
            fused_mb=(h == 128) * n * h * 192 / 1e6,
        )
    elements = dict(
        dequant_gather=n * 576,
        raw_gather=n * 576,
        latent_cast=n * 512,
        kv_cast=n * h * 256,
        suffix_lse=len(lengths) * q * h,
    )
    return dict(startup=1.0, million_elements=elements[stage] / 1e6)


def cost(profile, stage, h, q, lengths, sm):
    work = features(stage, h, q, lengths, sm)
    return sum(work[k] * weight for k, weight in profile["coefficients"][stage].items())
