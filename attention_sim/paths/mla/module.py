"""TP1 DeepSeek-V3 MLA graph. Costs in microseconds, lengths in logical tokens."""

from functools import lru_cache

from attention_sim.hardware.loader import read_profile
from attention_sim.microarch.projections import worker_linear, worker_profile
from attention_sim.paths.mla import decode as mla, chunk as mla_chunk, prefill as mla_prefill, prefill_precision as mla_prefill_precision, projected as mla_projected
from attention_sim.problem import integer


@lru_cache(maxsize=16)
def _gemm_profile(sku, precision):
    from gemm_sim.hardware import load_profile

    return load_profile("library", sku, precision=precision)


@lru_cache(maxsize=8192)
def linear(sku, precision, m, n, k):
    from gemm_sim.registry import library_prediction

    problem = dict(dtype=precision, m=m, n=n, k=k)
    if precision == "nvfp4":
        problem["cache"] = "single_weight_graph"
    result = library_prediction(problem, _gemm_profile(sku, precision))
    if "prediction" not in result:
        raise ValueError(result.get("reason", "unsupported projection"))
    return result["prediction"]["us"]


@lru_cache(maxsize=4)
def _profile(name):
    return read_profile(name)


@lru_cache(maxsize=16384)
def _attention(b, h, q, p, compute, cache, phase, *, local=False):
    if phase == "generation":
        if local:
            from attention_sim.microarch.auxiliary import latent_decode
            return latent_decode(b,h,p+1,cache)
        return mla_projected.predict(dict(mla.shape_spec(b, h, p + 1), kv_dtype=cache))[
            "service_us"
        ]
    spec = dict(
        mla_prefill.shape_spec(b, h, q),
        kv_dtype=cache,
        prefill_compute_dtype=compute,
        boundary="total",
    )
    for request in spec["requests"]:
        request["past_tokens"] = p
    if p:
        return mla_chunk.predict(spec)["service_us"]
    out = mla_prefill_precision.predict(spec, module=local)
    if local:
        # Concatenating BF16 query content and rotary lanes reads and writes
        # all 192 elements per head. Reuse the worker's streaming service.
        concat = copy_us(b * q * h * 192)
    else:
        prof = _profile("mla_chunk.json")
        f = mla_chunk.features("concat", h, q, [q] * b, 148, prof["gemm_grid"])
        concat = sum(f[k] * v for k, v in prof["coefficients"]["concat"].items())
    return dict(
        core=out["core_us"],
        qkv_convert=out["boundary_us"]["convert"],
        kv_update=out["boundary_us"]["kv_update"],
        current_concat=concat,
    )


def copy_us(elements):
    r = worker_profile()["parameters"]
    return r["launch"] + max(r["vector"], 4 * elements / r["hbm_peak"])


def geometry(b, h, q, p, compute, cache, gemm, phase, sku, local=False):
    b, h, q, p = (
        integer(b, "batch"),
        integer(h, "q_heads"),
        integer(q, "query_tokens"),
        integer(p, "past_tokens", 0),
    )
    if h not in (1, 2, 4, 8, 16, 32, 64, 128) or phase not in ("context", "generation"):
        raise ValueError("expected DeepSeek-V3 head count and context or generation")
    if (compute, cache) not in (
        ("bf16", "bf16"),
        ("bf16", "fp8"),
        ("fp8", "fp8"),
    ) or gemm not in ("bf16", "fp8_block", "nvfp4"):
        raise ValueError("unsupported MLA precision combination")
    if phase == "context" and q == 1:
        if p:
            return dict(
                status="unsupported",
                reason="single-query context with prefix requires a backend witness",
            )
        out = geometry(b, h, 1, 0, "bf16", cache, gemm, "generation", sku, local)
        return dict(
            out, requested_phase="context", metadata_route="one-query absorbed decode"
        )

    if phase == "generation" and (q != 1 or compute != "bf16"):
        raise ValueError(
            "generation requires one query per request and BF16 module input"
        )
    if phase == "context" and p and gemm != "bf16":
        return dict(
            status="unsupported",
            reason="history KV projection is calibrated only for BF16 weights",
        )
    targets = _profile("dsa_portable.json")["targets"]
    if sku not in targets:
        raise ValueError("unknown target_spec")
    source, target = targets["b200"], targets[sku]
    ratio = {
        k: source[k] / target[k]
        for k in ("sm", "dense_bf16_flops_s", "scalar_flops_s", "dram_bytes_s")
    }
    m = b * q
    weights = dict(
        input_proj=(2112, 7168), q_proj=(h * 192, 1536), output_proj=(7168, h * 128)
    )
    if phase == "context" and not p:
        weights["current_kv_proj"] = (h * 256, 512)
    point = sku in ("b200", "b300")
    stages = {}
    intervals = {}

    def add(name, value, service, footprint=0):
        if point:
            stages[name] = value * service
        else:
            # Schedule/launch dominated vs resource-saturated execution at fixed route.
            # If residency is lost, charge an additional streaming read in the slow scenario.
            spill = (
                footprint / (target["dram_bytes_s"] / 1e6)
                if target["l2_bytes"] < footprint <= source["l2_bytes"]
                else 0
            )
            intervals[name] = [value * min(1, service), value * max(1, service) + spill]

    for name, (n, k) in weights.items():
        try:
            device = sku if point else "b200"
            t = (worker_linear(device, gemm, m, n, k, pack=True) if local
                 else linear(device, gemm, m, n, k))
        except ValueError as exc:
            return dict(status="unsupported", reason=f"{name}: {exc}")
        size = n * k * dict(bf16=2, fp8_block=1, nvfp4=0.5625)[gemm] + 2 * m * (n + k)
        # Published B300 GEMM profile already transfers its projection service.
        add(name, t, 1 if point else max(ratio.values()), size)
    profile = _profile("mla_module_local.json" if local else "mla_module.json")
    norm = profile["services"]
    for name, elements in (
        ("q_a_layernorm", m * 1536),
        ("kv_a_layernorm", m * 512),
        ("rotary_emb", m * (h + 1) * 64),
    ):
        intercept, slope = norm["rope" if name == "rotary_emb" else "rmsnorm"]
        if local:
            # Fixed-route assumption: startup is retained; only the element-dependent
            # service scales with the target scalar and memory resources.
            rate = max(ratio["scalar_flops_s"], ratio["dram_bytes_s"])
            work = slope * elements
            if point:
                stages[name] = intercept + work * rate
            else:
                spill = (
                    4 * elements / (target["dram_bytes_s"] / 1e6)
                    if target["l2_bytes"] < 4 * elements <= source["l2_bytes"]
                    else 0
                )
                intervals[name] = [
                    intercept + work * min(1, rate),
                    intercept + work * max(1, rate) + spill,
                ]
            continue
        add(
            name,
            intercept + slope * elements,
            max(ratio["scalar_flops_s"], ratio["dram_bytes_s"]),
            4 * elements,
        )
    for name, t in _attention(b, h, q, p, compute, cache, phase, local=local).items():
        traffic = b * (q + p) * 576 * (2 if cache == "bf16" else 1)
        service = (
            max(ratio["dense_bf16_flops_s"], ratio["sm"], ratio["dram_bytes_s"])
            if not point
            else (
                ratio["dram_bytes_s"]
                if name in ("kv_update", "q_prepare", "gather", "history_gather") or (local and name=="current_concat")
                else ratio["dense_bf16_flops_s"]
            )
        )
        add(name, t, service, traffic if name in ("core", "history_attention") else 0)
    result = dict(
        family="mla",
        boundary="module",
        target_spec=sku,
        phase=phase,
        projection_dtype=gemm,
        protocol="DeepSeek-V3 TP1 graph",
        validation_scope="experimental",
        profile_id=profile["id"],
    )
    if local:
        result["runtime_profile"] = "vllm_032"
        result["gemm_profile_id"] = worker_profile(sku if point else "b200")["id"]
    if point:
        return dict(
            result,
            status="estimated",
            latency_us=sum(stages.values()),
            service_us=stages,
        )
    return dict(
        result,
        status="scenario",
        scenario_us=[sum(v[i] for v in intervals.values()) for i in (0, 1)],
        stage_scenario_us=intervals,
        assumption="unchanged software route; launch/resident through compute or memory saturated, including one extra streaming read on loss of residency",
    )


def predict(spec, *, local=False):
    valid = {
        "family",
        "boundary",
        "layout",
        "page_size",
        "q_heads",
        "requests",
        "phase",
        "target_spec",
        "prefill_compute_dtype",
        "kv_dtype",
        "projection_dtype",
    }
    if (
        set(spec) - valid
        or spec.get("layout", "paged") != "paged"
        or spec.get("page_size", 64) != 64
    ):
        raise ValueError("expected uniform private paged DeepSeek-V3 TP1 module")
    req = spec["requests"]
    if (
        not req
        or any(
            set(r) != {"id", "query_tokens", "past_tokens"}
            or not isinstance(r["id"], str)
            or not r["id"]
            for r in req
        )
        or len({r["id"] for r in req}) != len(req)
    ):
        raise ValueError("expected distinct requests")
    lengths = {
        (
            integer(r["query_tokens"], "query_tokens"),
            integer(r["past_tokens"], "past_tokens", 0),
        )
        for r in req
    }
    if len(lengths) != 1:
        return dict(
            status="unsupported",
            reason="module profile requires uniform request geometry",
        )
    q, p = lengths.pop()
    return geometry(
        len(req),
        spec["q_heads"],
        q,
        p,
        spec.get("prefill_compute_dtype", "bf16"),
        spec.get("kv_dtype", "bf16"),
        spec.get("projection_dtype", "bf16"),
        spec.get("phase", "context" if q > 1 else "generation"),
        spec.get("target_spec", "b200"),
        local,
    )
