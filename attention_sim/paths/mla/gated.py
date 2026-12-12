"""Kimi K3 BF16 single-rank absorbed decode on B200 (standard CUDA graph)."""

from attention_sim.microarch.projections import gemm_profile, linear_us

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.mla_worker import estimate
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.mla.decode import shape

HEADS = (12, 24, 48, 96)


def primitive_times(profile, b, h):
    route = "fused" if b >= 512 else "parallel"
    return {
        stage: curve(points, b)
        for stage, points in profile["operators"][str(h)][route].items()
    }


def predict(spec, base_path=None, profile_path=None, *, core_us=None):
    if spec.get("position_encoding", "none") != "none":
        raise ValueError("K3 gated decode requires NoPE")
    clean = {k: v for k, v in spec.items() if k != "position_encoding"}
    b, h, k = shape(dict(clean, boundary="core"))
    if h not in HEADS or b > 1024 or k > 8193:
        return dict(
            status="unsupported",
            boundary="gated_module",
            reason="requires 12/24/48/96 local heads, B<=1024 and KV<=8193",
        )
    base = load(base_path)
    p = read_profile("mla_gated.json", profile_path)
    if p["kind"] != "kimi_k3_nope_bf16" or p["base_id"] != base["id"]:
        raise ValueError("incompatible K3 profile")
    stages = primitive_times(p, b, h)
    if core_us is not None:
        stages["core"] = core_us
        core_backend = "cute-dsl"
    elif h in (24, 96):
        by_batch = p["cute_core_us"][str(h)]
        # Finite support in the high-batch corner: do not clamp an unmeasured long context.
        adjacent = sorted(map(int, by_batch))
        lo = max(n for n in adjacent if n <= b)
        hi = min(n for n in adjacent if n >= b)
        if k > min(max(map(int, by_batch[str(n)])) for n in (lo, hi)):
            return dict(
                status="unsupported",
                boundary="gated_module",
                reason="outside CuTe core probe coverage",
            )
        stages["core"] = curve({n: curve(by_batch[str(n)], k) for n in (lo, hi)}, b)
        core_backend = "cute-dsl"
    else:
        worker = read_profile("mla_worker.json")
        stages["core"] = estimate(b, h, k, base["sm"], base, worker)["core_us"]
        core_backend = "trtllm-gen"
    width = h * 128
    stages["q_proj"] = linear_us(b, h * 192, 1536)
    stages["output_proj"] = linear_us(b, 7168, width)
    projected = sum(stages[s] for s in ("q_absorb", "pack_cache", "core", "v_up"))
    if b < 512:
        stages["input_proj"] = linear_us(b, 2112, 7168)
        stages["gate_proj"] = linear_us(b, width, 7168)
        main = stages["input_proj"] + stages["norm"] + stages["q_proj"] + projected
        fork = max(main, stages["gate_proj"])
        # Both streams draw from one HBM interface once their weights exceed L2.
        weight_bytes = 2 * (7168 * (2112 + width) + 1536 * h * 192 + h * 256 * 512)
        if weight_bytes > base["l2"]:
            fork = max(fork, weight_bytes / max(base["hbm"].values()))
        before_gate = fork
        projection_mode = "parallel"
    else:
        stages["input_gate_proj"] = linear_us(b, 2112 + width, 7168)
        before_gate = (
            stages["input_gate_proj"] + stages["norm"] + stages["q_proj"] + projected
        )
        projection_mode = "fused"
    elapsed = before_gate + stages["gate_mul"] + stages["output_proj"]
    return dict(
        status="estimated",
        family="mla",
        boundary="gated_module",
        route="vllm_kimi_k3_nvidia",
        latency_us=elapsed,
        service_us=stages,
        boundary_us=dict(projected_body=projected, gated_module=elapsed),
        projection_mode=projection_mode,
        core_backend=core_backend,
        position_encoding="none",
        geometry=dict(
            batch=b, heads=h, kv_tokens=k, latent_cache_dim=576, output_shape=[b, 7168]
        ),
        profile_id=p["id"],
        gemm_profile_id=gemm_profile()["id"],
    )
