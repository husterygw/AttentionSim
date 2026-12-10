"""Shared BF16 projection estimates from the frozen B200 GEMM library model."""

from functools import lru_cache


@lru_cache(maxsize=1)
def gemm_profile():
    try:
        from gemm_sim.hardware import load_profile
    except ImportError as err:
        raise ValueError(
            "BF16 module projections require the gemm-sim Python package"
        ) from err
    return load_profile("library", "b200", precision="bf16")


@lru_cache(maxsize=512)
def linear_us(m, n, k):
    profile = gemm_profile()
    from gemm_sim.registry import library_prediction

    return library_prediction(dict(m=m, n=n, k=k, dtype="bf16"), profile)["prediction"][
        "us"
    ]
