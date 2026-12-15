"""Expanded first-prompt attention with independent compute and latent-cache precisions."""

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.mla_ragged import work, group
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.mla import prefill as mla_prefill


def predict(spec, base_path=None, profile_path=None, *, module=False):
    clean = dict(spec)
    storage = clean.pop("kv_dtype", "bf16")
    compute = clean.pop("prefill_compute_dtype", "bf16")
    boundary = clean.pop("boundary", "core")
    if (
        storage not in ("bf16", "fp8", "fp8_e4m3")
        or compute not in ("bf16", "fp8", "fp8_e4m3")
        or (compute != "bf16" and storage == "bf16")
    ):
        raise ValueError("supported MLA prefill modes: BF16/BF16, BF16/E4M3, E4M3/E4M3")
    if boundary not in ("core", "prepare_core", "total"):
        raise ValueError("unknown prefill boundary")
    b, h, q = mla_prefill.shape(clean)
    if h not in (1, 2, 4, 8, 16, 32, 64, 128):
        return dict(
            status="unsupported",
            boundary=boundary,
            reason="outside MLA head-count coverage",
        )
    base = load(base_path)
    p = read_profile("mla_ragged.json", profile_path)
    if p["kind"] != "mla_ragged_prefill_precision" or p["base_id"] != base["id"]:
        raise ValueError("incompatible B200 prefill precision profile")
    tokens = b * q

    def stage(name, n):
        if module:
            from attention_sim.microarch.auxiliary import vector
            if name == "convert":
                # 192 + 192 + 128 elements per head. Conversion involves
                # three distinct Q/K/V launches in the prepared path.
                sustained = p["stage_us"]["convert"]["1048576"] / 1048576
                return max(3 * vector(0), n*sustained)
            width = 2 if name=="write_bf16" else 1
            return vector(n*576*(2+width))
        pts = p["stage_us"][name]
        return curve(pts, n) * max(1, n / max(map(int, pts)))

    write = stage("write_bf16" if storage == "bf16" else "write_fp8", tokens)
    cast = 0.0
    if compute == "bf16":
        out = mla_prefill.predict(clean, base_path)
    else:
        schedule, f = work(b, h, q, q, base["sm"])
        parts = {name: f[name] * c for name, c in p["coefficients"][group(q)].items()}
        core = sum(parts.values())
        pairs = b * h * q * (q + 1) // 2
        out = dict(
            status="estimated",
            family="mla",
            route="trtllm_ragged_mla_prefill",
            core_us=core,
            profile_id=p["id"],
            service_us={"ragged_forward": core},
            schedule=schedule,
            geometry=dict(
                batch=b,
                heads=h,
                query_tokens=q,
                qk_dim=192,
                value_dim=128,
                v_head_stride=128,
                valid_pairs=pairs,
                qk_flops=384 * pairs,
                pv_flops=256 * pairs,
                partial_bytes=0,
                issued_tile_pairs=schedule["issued_kv_tiles"] * 256 * 128,
                core_payload_bytes=tokens * h * 768,
            ),
            validation_scope="B200 uniform first prompts, expanded E4M3 Q/K/V, BF16 output",
        )
        cast = stage("convert", tokens * h)
    core = out["core_us"]
    times = dict(
        core=core,
        convert=cast,
        kv_update=write,
        prepare_core=cast + core,
        total=write + (cast + core),
    )
    services = dict(out["service_us"])
    if boundary != "core" and cast:
        services["qkv_convert"] = cast
    if boundary == "total":
        services["kv_update"] = write
    return dict(
        out,
        kv_dtype="bf16" if storage == "bf16" else "fp8_e4m3",
        prefill_compute_dtype="bf16" if compute == "bf16" else "fp8_e4m3",
        output_dtype="bf16",
        boundary=boundary,
        latency_us=times[boundary],
        boundary_us=times,
        service_us=services,
        dominant=max(services, key=services.get),
        preparation_profile_id=p["id"],
        cache_write_bytes=tokens * 576 * (2 if storage == "bf16" else 1),
    )
