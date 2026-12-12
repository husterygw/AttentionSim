"""Single-token vLLM absorbed decode including the two BF16 batched projections."""

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.mla import decode as mla, fp8 as mla_fp8


def projection_times(profile, tokens, heads):
    times = {}
    for stage, by_head in profile["projection_us"].items():
        points = by_head[str(heads)]
        limit = max(map(int, points))
        times[stage] = curve(points, tokens) * max(1, tokens / limit)
    return times


def predict(spec, base_path=None, projection_path=None):
    dtype = spec.get("kv_dtype", "bf16")
    fp8 = dtype in ("fp8", "fp8_e4m3")
    clean = dict(spec, boundary="core")
    core = mla_fp8.predict(clean, base_path) if fp8 else mla.predict(clean, base_path)
    if core["status"] != "estimated":
        return dict(core, boundary="projected_decode")
    b, h, _ = mla.shape(dict(clean, kv_dtype="bf16"))
    profile = read_profile("mla_projected.json", projection_path)
    prep = read_profile("mla_fp8_worker.json")
    if (
        profile["kind"] != "mla_bf16_head_bmm"
        or profile["base_id"] != load(base_path)["id"]
    ):
        raise ValueError("incompatible MLA projection profile")
    base_times = mla_fp8.boundaries(
        core["core_us"], "fp8" if fp8 else "bf16", b, h, prep
    )
    projections = projection_times(profile, b, h)
    stages = dict(
        kv_update=base_times["kv_update"],
        q_absorb=projections["q_absorb"],
        q_prepare=base_times["q_prepare"],
        core=core["core_us"],
        v_up=projections["v_up"],
    )
    elapsed = sum(stages.values())
    return dict(
        core,
        boundary="projected_decode",
        latency_us=elapsed,
        projected_decode_us=elapsed,
        boundary_us=dict(**base_times, **projections, projected_decode=elapsed),
        service_us=stages,
        dominant=max(stages, key=stages.get),
        projection_profile_id=profile["id"],
        preparation_profile_id=prep["id"],
        projection_dtype="bf16",
        output_dtype="bf16",
        geometry=dict(
            core["geometry"],
            projected_output_shape=[b, h, 128],
            flops_per_projection=2 * b * h * 128 * 512,
            weight_bytes_per_projection=h * 128 * 512 * 2,
        ),
        validation_scope="B200 single-device uniform single-token decode, post-RoPE Q and normalized latent, BF16 projection weights",
    )
