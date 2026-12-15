"""TP1 projections. GemmSim owns tiling, split-K, weight misses and reduction."""

from collections import ChainMap
from functools import lru_cache


WEIGHTS = {
    "kda": {"qkvgfab": (49376, 7168), "fb": (12288, 128), "output": (7168, 12288)},
    "gdn": {"qkvz": (12288, 4096), "ba": (64, 4096), "output": (4096, 4096)},
}


@lru_cache(maxsize=4)
def hardware(target):
    from attention_sim.microarch.projections import worker_profile

    return worker_profile(target)


@lru_cache(maxsize=4096)
def projection(target, m, n, k, hbm=None):
    from gemm_sim import predict_projection

    p = hardware(target)
    if hbm is not None:
        # The worker streams 128x64 BF16 packets (16 KiB), not 32 KiB.
        p = dict(p, parameters=ChainMap({"hbm_peak": hbm}, p["parameters"]))
    # The three module weights are disjoint, with additional state and KV traffic.
    # Model the cyclic worker scan separately from a repeated isolated weight.
    # Narrow reductions split across K. Wide projections also split for
    # small decode tiles. Dispatch is a geometry prior, not a latency table.
    split = 4 if n <= 64 and m < 1024 else 2 if (m <= 16 and k >= 4096) or (k > 8192 and m <= 128) else 1
    info = predict_projection(dict(m=m, n=n, k=k, cache="streaming", split_k=split), p)
    names = {"bf16_fill"}
    if split > 1:
        names.update(("launch", "split_k"))
    bound = info["dominant"]
    if bound in ("hbm", "l2"):
        rates = p["parameters"]
        peak = rates[bound + "_peak"]
        saturated = min(info["ctas"], p["sm"]) * rates[bound + "_one"] >= peak
        if not (hbm is not None and bound == "hbm" and saturated):
            names.add(bound + ("_peak" if saturated else "_one"))
    else:
        names.add("bf16_step" if bound == "pipeline" else "bf16")
    return info, frozenset(names)
