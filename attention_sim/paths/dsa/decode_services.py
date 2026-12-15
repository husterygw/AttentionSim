"""SM100 sparse decode. Independent gather is a diagnostic, not part of the fused time."""

from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.migration.worker import target_specs

PROFILE = "dsa_decode_services.json"


def backend(heads):
    return "FLASHINFER_MLA_SPARSE" if heads <= 16 else "FLASHMLA_SPARSE"


def work(b, h, k, features, src, dst):
    pages, adjacent, _, _ = features
    sm = dst["sm"]
    scale = src["sm"] / sm
    scalar = src["scalar_flops_s"] / dst["scalar_flops_s"] / scale
    tensor = src["dense_bf16_flops_s"] / dst["dense_bf16_flops_s"] / scale
    # Private pages and distinct IDs make each selected BF16 latent unique.
    # The fused kernel also reads the 512-element V prefix through L2.
    payload = b * k * 576 * 2
    touched = round(b * 2**pages) * 64 * 576 * 2
    footprint = payload + b * (h * (576 + 512) * 2 + 2048 * 4)
    miss = max(0.0, 1 - dst["l2_bytes"] / footprint)
    hbm = payload * miss / (dst["dram_bytes_s"] / 1e6)
    # Per-device L2 throughput is not available on the speculative SKUs.
    # Use aggregate scalar throughput as a proxy, with an independent
    # multiplier only for sensitivity analysis.
    rate = dst.get("l2_rate_multiplier", 1.0)
    if rate <= 0:
        raise ValueError("L2 service multiplier must be positive")
    l2 = b * k * (576 + 512) * 2 / 1e6 * scale * scalar / rate
    scattered = max(0, touched - payload) / max(touched, payload) + (1 - adjacent if k > 1 else 0)
    tiles = ceil(k / 128)
    if h <= 16:
        # FlashInfer can launch up to 8 KV splits x 4 output partitions per row.
        fill = min(1.0, 32 * b / sm)
        partitions = min(32, 1 << (max(1, sm // b).bit_length() - 1))
        fused = dict(
            setup=1.0,
            partition=fill * scalar,
            issue=(tiles - 1) * tensor,
            shared=l2,
            scattered=l2 * scattered,
            serialized=tiles / partitions * tensor,
        )
    else:
        # h32 is padded to the h64 kernel. h128 has two CTAs per row.
        paired = h == 128
        waves = ceil(b / (sm // (2 if paired else 1)))
        fused = dict(
            setup=1.0,
            pad=float(h == 32) * scalar,
            serial=(tiles - 1) * waves * tensor if not paired else 0.0,
            parallel=(tiles - 1) * waves * tensor if paired else 0.0,
            shared=l2,
            scattered=l2 * scattered,
            pair_bytes=l2 if paired else 0.0,
            pad_bytes=l2 if h == 32 else 0.0,
        )
    gather = dict(
        launch=1.0, movement=(payload + b * k * 8) / 1e6 * scale * scalar / rate, scattered=l2 * scattered
    )
    return fused, gather, hbm


def estimate(b, h, k, feature, profile, target="b200", *, specs=None):
    specs = target_specs() if specs is None else specs
    src, dst = specs["b200"], specs[target]
    fused, gather, hbm = work(b, h, k, feature, src, dst)

    def service(stage, quantities):
        return max(hbm, sum(profile[stage][key] * value for key, value in quantities.items() if value))

    return dict(
        index_mapping=profile["mapping"],
        fused_attention=service(backend(h), fused),
        gather=service("gather", gather),
    )


def services(b, h, k, feature, profile_path=None):
    p = read_profile(PROFILE, profile_path)
    return estimate(b, h, k, feature, p), p["id"]
