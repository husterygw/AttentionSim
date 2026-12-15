"""DeepSeek-V3 compiled worker layer, B200 FLASHINFER_MLA with 32-token pages."""

from math import ceil

from attention_sim.paths.mla import module as mla_module, projected as mla_projected, target as mla_target, worker_services as mla_worker_decode
from attention_sim.problem import integer
from attention_sim.microarch.auxiliary import head_bmm, vector

PROFILE = "mla_worker_module.json"
PAGE_SIZE = 32
CAPTURE_MAX_LENGTH = 8192
H = 128


def decode_features(stage, b, length, cache):
    width = 1 if cache == "fp8" else 2
    if stage == "core":
        tiles = ceil(length / 256)
        page_mb = b * ceil(length / PAGE_SIZE) * (4 + PAGE_SIZE * 576 * width) / 1e6
        partial_mb = b * H * max(0, tiles - 1) * (512 * 2 + 8) / 1e6
        return 1.0, page_mb, partial_mb
    elements = b * (576 if stage == "kv_update" else H * 576)
    return 1.0, elements / 1e6


def glue_features(stage, tokens):
    width = {"dual_norm": 2048, "rope": (H + 1) * 64, "prefill_output_copy": H * 128}
    return 1.0, tokens * width[stage] / 1e6


def projection_features(dtype, m, n, k, sku, l2_bytes):
    packed = {"bf16": 2, "fp8_block": 1 + 1 / 128**2, "nvfp4": 0.5 + 1 / 16}[dtype]
    size = n * k * packed
    if dtype == "fp8_block":
        return (
            1.0,
            min(size, l2_bytes) / 1e6,
            max(0, size - l2_bytes) / 1e6,
            2 * m * n * k / 1e12,
        )
    # Isolate the token-dependent part of GEMM-Sim from its standalone launch
    # and quantization at small M. Standing weight traffic is fitted separately.
    work = max(
        0,
        mla_module.linear(sku, dtype, m, n, k)
        - mla_module.linear(sku, dtype, min(m, 32), n, k),
    )
    return 1.0, min(size, l2_bytes) / 1e6, max(0, size - l2_bytes) / 1e6, work


def stage_specs(b, q, p, phase):
    m = b * q
    # Default worker graph choices in this panel use power-of-two batch sizes and
    # prefill lengths. Prefill larger than the capture limit uses compiled kernels.
    dims = {
        "input_proj": (m, 2112, 7168),
        "q_proj": (m, H * 192, 1536),
        "output_proj": (m, 7168, H * 128),
    }
    if phase == "context":
        dims["current_kv_proj"] = (m, H * 256, 512)
    return dims


def projection_cost(dtype, m, n, k, sku, profile, src, tgt, tensor, point):
    from attention_sim.microarch.projections import worker_linear

    cost = worker_linear(sku if point else "b200", dtype, m, n, k)
    return 0, cost, 1 if point else tensor


def predict(spec):
    page = integer(spec.get("page_size", PAGE_SIZE), "page_size")
    if page != PAGE_SIZE or spec.get("layout", "paged") != "paged":
        raise ValueError("worker MLA requires 32-token private pages")
    if set(spec) - {
        "family",
        "boundary",
        "layout",
        "page_size",
        "target_spec",
        "q_heads",
        "capture_max_length",
        "requests",
        "phase",
        "projection_dtype",
        "prefill_compute_dtype",
        "kv_dtype",
    }:
        raise ValueError("unknown worker MLA field")
    req = spec["requests"]
    if not req or any(set(r) != {"id", "query_tokens", "past_tokens"} for r in req):
        raise ValueError("worker MLA requires request ids and query/history lengths")
    if any(not isinstance(r["id"], str) or not r["id"] for r in req) or len(
        {r["id"] for r in req}
    ) != len(req):
        raise ValueError("worker MLA requires distinct, nonempty request ids")
    lengths = {
        (
            integer(r["query_tokens"], "query_tokens"),
            integer(r["past_tokens"], "past_tokens", 0),
        )
        for r in req
    }
    if len(lengths) != 1:
        return {
            "status": "unsupported",
            "reason": "worker MLA requires uniform lengths",
        }
    q, p = lengths.pop()
    b, m = len(req), len(req) * q
    phase = spec.get("phase", "context" if q > 1 else "generation")
    cache = spec.get("kv_dtype", "bf16")
    compute = spec.get("prefill_compute_dtype", "bf16")
    gemm = spec.get("projection_dtype", "bf16")
    sku = spec.get("target_spec", "b200")
    if (
        spec["q_heads"] != H
        or b > 32
        or b * (p + q) > 8192
        or ((q == 1 and phase != "generation") or (q > 1 and (p or phase != "context")))
    ):
        return {
            "status": "unsupported",
            "reason": "worker profile covers TP1 first prefill and single-token decode in the measured batch and token range",
        }
    if (
        gemm not in ("bf16", "fp8_block", "nvfp4")
        or (compute, cache) not in (("bf16", "bf16"), ("bf16", "fp8"), ("fp8", "fp8"))
        or (phase == "generation" and compute != "bf16")
    ):
        raise ValueError("unsupported worker MLA precision")
    targets = mla_module._profile("dsa_portable.json")["targets"]
    if sku not in targets:
        raise ValueError("unknown target_spec")
    src, tgt = targets["b200"], targets[sku]
    profile = mla_module._profile(PROFILE)
    if (
        spec.get("capture_max_length", CAPTURE_MAX_LENGTH)
        != profile["capture_max_length"]
    ):
        return {
            "status": "unsupported",
            "reason": "worker graph capture length differs from the calibrated profile",
        }
    if f"{phase}/{compute}/{cache}/{gemm}" not in profile["routes"]:
        return {
            "status": "unsupported",
            "reason": "worker dispatch was not confirmed for this precision",
        }
    point = sku in ("b200", "b300")
    scalar = max(src[k] / tgt[k] for k in ("dram_bytes_s", "scalar_flops_s"))
    tensor = max(src[k] / tgt[k] for k in ("dram_bytes_s", "dense_bf16_flops_s", "sm"))
    values, intervals = {}, {}
    decode_model = (
        mla_module._profile(mla_worker_decode.PROFILE)
        if phase == "generation"
        else None
    )

    def add(stage, fixed, work, factor):
        values[stage] = values.get(stage, 0) + fixed + work * factor
        lower, upper = intervals.get(stage, (0, 0))
        intervals[stage] = [
            lower + fixed + work * min(1, factor),
            upper + fixed + work * max(1, factor),
        ]

    from attention_sim.microarch.projections import worker_profile

    hw = worker_profile(sku if point else "b200")

    def vector_stage(stage, size, ops=0):
        add(stage, 0, vector(size, ops, profile=hw), 1 if point else scalar)

    for name, (gm, gn, gk) in stage_specs(b, q, p, phase).items():
        if decode_model is not None and name == "output_proj" and gemm != "bf16":
            if gemm == "nvfp4":
                from gemm_sim import predict_projection
                projection = predict_projection(
                    dict(dtype=gemm,m=gm,n=gn,k=gk,cache="streaming",activation="dynamic"), hw
                )
                add("output_quant", 0, projection["stages_us"]["activation_quant"], 1 if point else scalar)
                add("output_proj", 0, projection["stages_us"]["gemm"], 1 if point else tensor)
                continue
            for part in mla_worker_decode.output_stages(
                decode_model, gemm, b, src, tgt, profile["projection"][gemm][0]
            ):
                add(*part)
            continue
        add(name, *projection_cost(gemm, gm, gn, gk, sku, profile, src, tgt, tensor, point))
    vector_stage("dual_norm", m * 2048 * 4, m * 2048 * 6)
    # Rotary lanes are scattered across heads. Preserve the independent
    # compiled-kernel probe, which includes the strided cache accesses.
    start, slope = profile["glue"]["rope"]
    add("rope", start, slope * glue_features("rope",m)[1], scalar)
    if phase == "context":
        vector_stage("prefill_output_copy", m * H * 128 * 4)
    if phase == "generation":
        width = 1 if cache == "fp8" else 2
        vector_stage("kv_update", b * 576 * (2 + width))
        vector_stage("q_prepare", b * H * 576 * (2 + width))
        if decode_model is not None:
            reduce = mla_worker_decode.has_external_reduction(b)
            start, *slopes = decode_model["core"][cache][
                "external" if reduce else "internal"
            ]
            _, *work = mla_worker_decode.main_features(b, p + 1, cache)
            add(
                "core",
                start,
                sum(x * y for x, y in zip(slopes, work, strict=True)),
                tensor,
            )
            if reduce:
                start, slope = decode_model["reduction"]
                _, work = mla_worker_decode.reduction_features(b, p + 1)
                add(
                    "core_reduction",
                    start,
                    slope * work,
                    src["dram_bytes_s"] / tgt["dram_bytes_s"],
                )
        projections = head_bmm(b, H, profile=hw)
        for stage, latency in projections.items():
            add(stage,0,latency,1 if point else tensor)
    else:
        for stage, latency in mla_module._attention(
            b, H, q, p, compute, cache, phase, local=True
        ).items():
            add(stage, 0, latency, tensor if stage == "core" else scalar)
    out = {
        "family": "mla",
        "boundary": "module",
        "execution": "vllm_worker",
        "runtime_profile": "vllm_032_inductor",
        "projection_dtype": gemm,
        "profile_id": profile["id"],
        "target_spec": sku,
        "phase": phase,
        "page_size": page,
        "capture_max_length": profile["capture_max_length"],
        "backend": "FLASHINFER_MLA"
        if q == 1
        else "TRTLLM_RAGGED"
        if compute == "fp8"
        else "FLASH_ATTN",
        "measurement_boundary": "attention GPU activity from input GEMM through output GEMM",
        "validation_scope": "TP1 compiled DeepSeek-V3 worker on B200",
    }
    if decode_model is not None:
        out["decode_profile_id"] = decode_model["id"]
        out["external_reduction"] = mla_worker_decode.has_external_reduction(b)
    if point:
        return dict(
            out,
            status="estimated",
            latency_us=sum(values.values()),
            service_us=values,
            route_assumption="same worker dispatch as B200"
            if sku != "b200"
            else "B200 observed dispatch",
        )
    return mla_target.bound(
        dict(
            out,
            status="scenario",
            stage_scenario_us=intervals,
            assumption="B200 software route; fixed compiled glue startup, target scalar, tensor and memory rates",
        ),
        spec,
    )
