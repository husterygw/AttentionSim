"""B200 private 64-token paged E4M3 KV, BF16 input and output, static tensor scales."""

from math import ceil, prod
from attention_sim.hardware.loader import read_profile
from attention_sim.microarch.service_curve import curve
from attention_sim.paths import sm100 as bf16


def load(path=None):
    obj = read_profile("fp8_kv.json", path)
    if obj.get("format") != "e4m3fn":
        raise ValueError("invalid E4M3 KV service profile")
    return obj


def estimate(shape, window, base, waves, profile, sm_budget=None):
    if profile["bf16_profile_id"] != waves["id"]:
        raise ValueError("mismatched BF16 calibration")
    plan = bf16.estimate(shape, window, base, waves, sm_budget)
    b, h, g, q, p = shape
    k = p + q
    span = min(k, window or k)
    decode = q == 1
    c = prod(plan["grid"])
    kt = plan["kv_tile"]
    split = plan["splits"]
    if decode:
        padded = min(k, span + kt - 1) if window and span < k else span
        longest = min(span, ceil(ceil(padded / kt) / split) * kt)
        steps = ceil(longest / kt)
    else:
        tiles = []
        for i in range(0, q, plan["q_tile"]):
            end = p + min(q, i + plan["q_tile"])
            lo = max(0, p + i + 1 - window) if window else 0
            tiles.append(ceil(end / kt) - lo // kt)
        steps = sum(tiles) / len(tiles) if c > base["sm"] else max(tiles)
    phase = "decode" if decode else "prefill"

    def factor(n):
        return curve(
            {x: curve(pts, n) for x, pts in profile["tile_ratio"][phase].items()}, c
        )

    costs = dict(plan["service_us"])
    costs["tile_pipeline"] *= factor(steps)
    costs["wave_admission"] *= factor(2)
    costs["startup"] *= factor(2)
    costs["quant_q"] = bf16.extrapolate(profile["quant_q"], b * h * q)
    requested = plan["kv_requested_bytes"] // 2
    unique = plan["kv_unique_bytes"] // 2
    # FMHA consumes one FP8 Q and emits one BF16 O; the separate Q cast is timed above.
    io = b * h * q * 128 * 3
    tier = "l2" if unique + io <= base["l2"] else "hbm+l2"
    mem = (requested + io) / curve(base["l2_bw"], c)
    if tier != "l2":
        mem = max(mem, (unique + io) / curve(base["hbm"], c))
    if decode:
        bandwidth = max(base["l2_bw" if tier == "l2" else "hbm"].values())
        delta = {
            x: max(0, bf16.extrapolate(pts, longest) - pts["1"])
            for x, pts in profile["kv_read"].items()
        }
        mem = max(
            (unique + io) / bandwidth,
            min(mem, bf16.extrapolate(delta, c) + io / bandwidth),
        )
    costs["data_access"] = mem
    core = (
        costs["quant_q"]
        + costs["counter_clear"]
        + costs["startup"]
        + max(costs["tile_pipeline"] + costs["wave_admission"], mem)
        + costs["reduction"]
    )
    update = curve(
        {x: bf16.extrapolate(pts, b * q) for x, pts in profile["update"].items()}, g
    )
    return dict(
        plan,
        core_us=core,
        combined_us=core + update,
        update_us=update,
        kv_requested_bytes=requested,
        kv_unique_bytes=unique,
        memory_tier=tier,
        service_us=costs,
        input_dtype="bf16",
        fmha_q_dtype="fp8_e4m3",
        kv_dtype="fp8_e4m3",
        output_dtype="bf16",
    )


def predict_runtime(problem, base, waves, profile, sm_budget=None):
    lengths = {(r.query, r.past) for r in problem.requests}
    if (
        len(lengths) != 1
        or problem.cache != "warm"
        or (problem.dim, problem.value_dim) != (128, 128)
        or problem.splits != 1
        or problem.page_size != 64
        or problem.layout != "paged"
        or len({pg for r in problem.requests for pg in r.pages})
        != sum(len(r.pages) for r in problem.requests)
    ):
        return dict(
            status="unsupported",
            reason="requires warm uniform private 64-token pages, D=128 and automatic splits",
        )
    q, p = next(iter(lengths))
    if (q == 1) != (problem.route == "decode"):
        return dict(status="unsupported", reason="vLLM routes by query length")
    b = len(problem.requests)
    h = problem.heads
    g = problem.kv_heads
    if (
        b * ceil((p + q) / 64) * 64 * g * 256 + b * q * h * 128 * 5
        > base["global_bytes"]
    ):
        return dict(status="invalid", reason="B200 capacity exceeded")
    est = estimate(
        [b, h, g, q, p], problem.window or 0, base, waves, profile, sm_budget
    )
    return dict(
        status="estimated",
        latency_us=est["core_us"],
        boundary="core",
        profile_id=profile["id"],
        dominant=max(est["service_us"], key=est["service_us"].get),
        **est,
    )
