"""Shared BF16 projection estimates from the frozen B200 GEMM library model."""

from functools import lru_cache


@lru_cache(maxsize=1)
def gemm_profile():
    try:
        from gemm_sim.hardware import load_profile
    except ImportError as err:
        raise ValueError("BF16 module projections require the gemm-sim Python package") from err
    return load_profile("library", "b200", precision="bf16")


@lru_cache(maxsize=512)
def linear_us(m, n, k):
    profile = gemm_profile()
    from gemm_sim.registry import library_prediction

    return library_prediction(dict(m=m, n=n, k=k, dtype="bf16"), profile)["prediction"]["us"]


@lru_cache(maxsize=4)
def worker_profile(target="b200"):
    """SM100 scenario. Scale per-SM L2 and pipeline rates with scalar per SM."""
    from gemm_sim import projection_profile
    from attention_sim.hardware.migration.worker import target_specs

    if target == "b200":
        return projection_profile()
    specs = target_specs()
    src, dst = specs["b200"], specs[target]
    return projection_profile(
        dict(
            sku=target,
            sm=dst["sm"],
            l2_bytes=dst["l2_bytes"],
            tensor_ratio=dst["dense_bf16_flops_s"] / src["dense_bf16_flops_s"],
            hbm_ratio=dst["dram_bytes_s"] / src["dram_bytes_s"],
            clock_ratio=dst["scalar_flops_s"] / src["scalar_flops_s"] * src["sm"] / dst["sm"],
        )
    )


def worker_linear(sku, dtype, m, n, k, *, pack=False):
    """The worker traverses distinct projection weights. Quantization belongs here."""
    from gemm_sim import predict_projection

    return predict_projection(
        dict(
            m=m,
            n=n,
            k=k,
            dtype=dtype,
            cache="streaming",
            activation="prepared" if dtype == "bf16" else "dynamic",
            pack_scales=pack and dtype == "fp8_block",
        ),
        worker_profile(sku),
    )["us"]


def worker_bf16(m, n, k):
    return worker_linear("b200", "bf16", m, n, k)
