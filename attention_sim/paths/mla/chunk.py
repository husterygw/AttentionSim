"""Uniform BF16 and E4M3 MLA extend; forecast only the new queries in this iteration."""

from math import isfinite
from attention_sim.microarch import mla_chunk_precision as e4m3
from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.mla import prefill as mla_prefill, prefill_precision as mla_prefill_precision
from attention_sim.problem import integer
from attention_sim.schedules.mla_chunk import history_chunks, rectangle


def features(stage, h, q, lengths, sm, gemm_grid):
    n = sum(lengths)
    rows = len(lengths) * h * q
    if stage == "history":
        sched = rectangle(h, q, lengths, sm)
        split = sched["reserved_splits"] > 1
        return dict(
            start=1.0,
            split=float(split),
            depth=sched["depth"],
            full_depth=sched["depth"] * (q > 128),
            traffic=n * h * 640 / 1e6,
            partial_mb=sum(sched["active_splits"]) * h * q * 516 / 1e6
            if split
            else 0.0,
        )
    if stage == "gather":
        return dict(start=1.0, rows=n / 1024)
    if stage == "projection":
        points = gemm_grid[str(h)]
        baseline = curve(points, n) * max(1, n / max(map(int, points)))
        return dict(
            start=1.0,
            gemm=baseline,
            activation_mb=n * 1024 / 1e6,
            output_mb=n * h * 512 / 1e6,
        )
    if stage == "concat":
        return dict(
            start=float(h != 128),
            fused_start=float(h == 128),
            rows=n / 1024,
            head_rows=n * h / 1024 if h != 128 else 0.0,
            fused_rows=n * h / 1024 if h == 128 else 0.0,
            streaming=max(0, n * h - 60000) / 1024 if h != 128 else 0.0,
        )
    if stage == "merge":
        return dict(start=1.0, rows=rows / 1024)
    raise ValueError(stage)


def predict(spec, base_path=None, profile_path=None):
    clean = dict(spec)
    boundary = clean.pop("boundary", "core")
    if boundary not in ("core", "forward_mha", "total"):
        raise ValueError("chunk boundary must be core, forward_mha or total")
    compute = clean.pop("prefill_compute_dtype", "bf16")
    storage = clean.pop("kv_dtype", "bf16")
    fp8 = ("fp8", "fp8_e4m3")
    low = compute in fp8
    quant = storage in fp8
    if (
        compute not in ("bf16", *fp8)
        or storage not in ("bf16", *fp8)
        or (low and not quant)
    ):
        raise ValueError(
            "supported chunk compute/cache: BF16/BF16, BF16/E4M3, E4M3/E4M3"
        )
    scale = clean.pop("kv_scale", 1.0)
    if (
        type(scale) not in (int, float)
        or not isfinite(scale)
        or scale <= 0
        or (not quant and scale != 1)
    ):
        raise ValueError("expected positive finite FP8 cache scale")
    capacity = integer(clean.pop("workspace_tokens", 65536), "workspace_tokens", 64)
    pasts = {integer(r["past_tokens"], "past_tokens", 0) for r in clean["requests"]}
    if len(pasts) != 1 or 0 in pasts:
        raise ValueError("chunked MLA requires uniform history")
    past = pasts.pop()
    clean["requests"] = [dict(r, past_tokens=0) for r in clean["requests"]]
    b, h, q = mla_prefill.shape(clean)
    if low and scale != 1:
        return dict(
            status="unsupported",
            boundary=boundary,
            reason="local TRTLLM_RAGGED history gather consumes raw E4M3 values; validated kv_scale=1",
        )
    cur = mla_prefill_precision.predict(
        dict(clean, kv_dtype=storage, prefill_compute_dtype=compute), base_path
    )
    if cur["status"] != "estimated":
        return dict(cur, boundary=boundary)
    base = load(base_path)
    prof = read_profile("mla_chunk.json", None if quant else profile_path)
    extra = read_profile("mla_chunk_precision.json", profile_path) if quant else None
    if quant and (
        extra["kind"] != "mla_e4m3_chunk"
        or extra["chunk_id"] != prof["id"]
        or extra["ragged_id"] != cur["preparation_profile_id"]
    ):
        raise ValueError("incompatible chunk precision profile")
    if prof["kind"] != "mla_bf16_chunk" or prof["base_id"] != base["id"]:
        raise ValueError("incompatible history prefill profile")

    def estimate(stage, lengths):
        f = features(stage, h, q, lengths, base["sm"], prof["gemm_grid"])
        return sum(f[k] * v for k, v in prof["coefficients"][stage].items())

    def precision_cost(stage, lengths):
        return e4m3.cost(extra, stage, h, q, lengths, base["sm"])

    chunks = history_chunks(b, past, capacity)
    part = dict(
        new_attention=cur["core_us"],
        history_attention=0.0,
        partial_copy=0.0,
        partial_merge=0.0,
        final_merge=estimate("merge", [past] * b),
    )
    prep = dict(
        new_projection=estimate("projection", [q] * b),
        new_concat=estimate("concat", [q] * b),
        history_gather=0.0,
        history_projection=0.0,
        history_concat=0.0,
    )
    if low:
        # Suffix FA4 baseline is replaced by the existing causal ragged predictor.
        # ComputeLSEFromMD and the base-2 to natural-log conversion follow it.
        part["new_lse"] = prof["copy_launch_us"] + precision_cost("suffix_lse", [q] * b)
        prep.update(
            new_qkv_cast=cur["boundary_us"]["convert"],
            history_latent_cast=0.0,
            history_kv_cast=0.0,
        )
    schedules = []
    for chunk in chunks:
        lengths = chunk["lengths"]
        schedules.append(
            (e4m3.rectangle if low else rectangle)(h, q, lengths, base["sm"])
        )
        part["history_attention"] += (
            precision_cost("history", lengths) if low else estimate("history", lengths)
        )
        prep["history_projection"] += estimate("projection", lengths)
        prep["history_gather"] += (
            precision_cost("raw_gather" if low else "dequant_gather", lengths)
            if quant
            else estimate("gather", lengths)
        )
        prep["history_concat"] += (
            precision_cost("fp8_concat", lengths)
            if low
            else estimate("concat", lengths)
        )
        if low:
            prep["history_latent_cast"] += precision_cost("latent_cast", lengths)
            prep["history_kv_cast"] += precision_cost("kv_cast", lengths)
        if len(chunks) > 1:
            continuation = int(chunk["starts"][0] > 0)
            if continuation:
                part["partial_merge"] += estimate("merge", lengths[:1])
            copies = len(lengths) - continuation
            if copies:
                # Two device copies: BF16 partial output and FP32 LSE.
                part["partial_copy"] += 2 * prof["copy_launch_us"] + copies * q * h * (
                    256 + 4
                ) * 2 / max(base["l2_bw"].values())
    core = sum(part.values())
    forward = core + sum(prep.values())
    update = cur["boundary_us"]["kv_update"]
    times = dict(core=core, forward_mha=forward, total=forward + update)
    stages = dict(**part, **prep, kv_update=update)
    scope = part if boundary == "core" else dict(**part, **prep)
    if boundary == "total":
        scope["kv_update"] = update
    return dict(
        status="estimated",
        validation_scope="B200 uniform warm paged history, DeepSeek-V3 dimensions",
        prefill_compute_dtype=cur["prefill_compute_dtype"],
        kv_dtype=cur["kv_dtype"],
        kv_scale=scale,
        dominant=max(scope, key=scope.get),
        family="mla",
        route="trtllm_ragged_mla_chunked_prefill"
        if low
        else "flash_attn_mla_chunked_prefill",
        boundary=boundary,
        latency_us=times[boundary],
        boundary_us=times,
        core_us=core,
        forward_mha_us=forward,
        total_us=times["total"],
        service_us=stages,
        profile_id=extra["id"] if quant else prof["id"],
        schedule=dict(
            workspace_tokens=capacity,
            chunks=chunks,
            history=schedules,
            suffix=cur["schedule"],
        ),
        geometry=dict(
            batch=b,
            heads=h,
            past_tokens=past,
            query_tokens=q,
            history_pairs=b * h * past * q,
            new_pairs=b * h * q * (q + 1) // 2,
            history_cache_bytes=b * past * (576 if quant else 1152),
            cache_write_bytes=b * q * (576 if quant else 1152),
        ),
    )
