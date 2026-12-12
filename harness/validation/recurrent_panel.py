"""Freeze RM19 shape panel and predictions before confirmation."""

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.sm100.worker_attention import estimate, profile
from attention_sim.paths.delta import gdn_packed, kda_fused
from attention_sim import Options, predict

# Previously unseen worker batches plus powers of two as batch controls.
WORKER = (
    1,
    2,
    4,
    6,
    8,
    10,
    11,
    13,
    14,
    16,
    18,
    19,
    23,
    26,
    27,
    29,
    30,
    32,
    34,
    35,
    36,
    37,
    38,
    39,
    42,
    43,
    44,
    45,
    46,
    47,
    50,
    51,
    52,
    53,
    54,
    55,
    58,
    59,
    60,
    61,
    62,
    64,
)
NATIVE = (3, 5, 7, 11, 13, 19, 23, 29, 37, 47, 53, 61)
GDN_NATIVE = (6, 9, 10, 14, 17, 22, 27, 33, 39, 45, 52, 59)
OPTIONS = Options(model="resource")


def spec(family, heads, b, cache, past=96):
    return dict(
        family=family,
        heads=heads,
        phase="decode",
        boundary="core",
        cache=cache,
        execution="vllm_worker" if cache == "worker" else "prepared",
        route="native_fused" if family == "kda" else "packed_decode",
        requests=[dict(id=str(i), past_tokens=past, query_tokens=1) for i in range(b)],
    )


def forecast(family, heads, b, cache, past=96):
    problem = spec(family, heads, b, cache, past)
    result = predict(problem, options=OPTIONS)
    if result["status"] != "estimated":
        raise ValueError(result)
    if cache == "worker":
        base = estimate(dict(kind=family, phase="decode", b=b, q=1, p=past), profile())
    else:
        legacy = {k: v for k, v in problem.items() if k not in ("execution", "phase", "cache")}
        base = (kda_fused if family == "kda" else gdn_packed).predict(legacy)
    return result, dict(resource=result["latency_us"], legacy=base.get("latency_us"))


def lock(family, worker):
    heads = (
        [96 if family == "kda" else 32]
        if worker
        else ([12, 24, 48, 96] if family == "kda" else [16, 32, 48, 64])
    )
    modes = ["worker"] if worker else ["hot", "cold", "rotating"]
    predictions = []
    for h in heads:
        for b in WORKER if worker else (GDN_NATIVE if family == "gdn" else NATIVE):
            for mode in modes:
                result, times = forecast(family, h, b, mode)
                predictions.append((h, b, mode, times, result["geometry"], result["traffic"]))
    return digest(
        dict(
            family=family,
            predictions=predictions,
            past=96,
            cache_id=read_profile("recurrent_cache.json")["id"],
        )
    )
