"""Native B200 worker services and their shape-dependent resource demands."""

from functools import lru_cache
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.paths.mla import module as mla_module, worker_module as mla_worker_module
from attention_sim.problem import integer


PROFILE = "worker_attention_services.json"
SM = 148
V4_FLOPS_PER_VISIT = 4 * 64 * 512
V4_PACKED_BYTES_PER_ROW = 584
V41_WORKSPACE_BYTES_PER_ROW = 512 * 2


@lru_cache(maxsize=1)
def profile():
    return read_profile(PROFILE)


def mqa_launch(batch):
    return "cga" if batch <= 4 else "static", min(16, SM // batch)


def mqa_demands(case, ramp):
    b, length = case["b"], case["p"] + 1
    cga, splits = mqa_launch(b)
    tiles = ceil(length / 256)
    width = 1 if case["cache"] == "fp8" else 2
    return {
        "launch": 1.0,
        "kv_page_mb": b * ceil(length / 16) * (16 * 256 * width + 4) / 1e6,
        "serial_rounds": max(0, ceil(tiles / splits) - 1),
        "underfilled_tiles": max(0, ramp - tiles) if cga == "cga" else 0.0,
    }


def causal_capped(q, p, cap):
    growing = max(0, min(q, cap - p))
    return growing * (p + (growing + 1) / 2) + (q - growing) * cap


def sparse_visits(case):
    b, q, p, ratio = (case[key] for key in ("b", "q", "p", "ratio"))
    window = b * causal_capped(q, p, 128)
    compressed = (
        b * sum(min((p + t) // ratio, 512) for t in range(1, q + 1))
        if ratio
        else 0
    )
    return window, compressed


def demands(case, stage):
    b, q, p = (case[k] for k in ("b", "q", "p"))
    n = b * q
    k = p + q
    h = case.get("heads", 128)
    if case["kind"] == "mla":
        if stage == "current":
            return {
                "launch": 1.0,
                "pair_gflop": 2 * b * h * q * (q + 1) * (192 + 128) / 1e9,
                "tile_waves": ceil(b * h * ceil(q / 128) / SM),
            }
        if stage == "history":
            return {
                "launch": 1.0,
                "pair_gflop": 2 * n * h * p * (192 + 128) / 1e9,
                "kv_mb": b * p * h * 640 / 1e6,
                "key_tiles": ceil(p / 128),
            }
        return {"launch": 1.0, "output_mb": n * h * 260 / 1e6}
    if case["kind"] == "gated":
        return {
            "launch": 1.0,
            "kv_mb": b * ceil(k / 32) * 32 * 1152 / 1e6,
            "split_blocks": ceil(k / 128),
            "output_mb": b * h * 512 * 2 / 1e6,
        }
    if case["kind"] == "kda":
        return {
            "launch": 1.0,
            "state_mb": 2 * b * h * 128**2 * 4 / 1e6,
            "tile_waves": ceil(b * h * ceil(q / 64) / SM),
            "tokens_k": n / 1000,
        }
    if case["kind"] == "dsa":
        if stage == "indexer":
            return {
                "launch": 1.0,
                "index_mb": b * k * 132 / 1e6,
                "dot_gflop": 2 * n * (p + (q + 1) / 2) * 64 * 128 / 1e9,
                "topk_elements_k": n * min(2048, k) / 1000,
            }
        visible = b * causal_capped(q, p, 2048)
        width = 1 if case["cache"] == "fp8" else 2
        return {
            "launch": 1.0,
            "pair_gflop": 2 * h * visible * (576 + 512) / 1e9,
            "cache_mb": b * min(2048 + q, k) * 576 * width / 1e6,
            "sparse_tiles": ceil(min(2048, k) / 128),
            "query_tiles": ceil(n * h / SM),
        }
    if case["kind"] in ("v4", "v41"):
        window, compressed = sparse_visits(case)
        width = V4_PACKED_BYTES_PER_ROW if case["kind"] == "v4" else 528
        compressed_width = V4_PACKED_BYTES_PER_ROW if case["kind"] == "v4" else 288
        return {
            "launch": 1.0,
            "pair_gflop": V4_FLOPS_PER_VISIT * (window + compressed) / 1e9,
            "kv_mb": (window * width + compressed * compressed_width) / 1e6,
            "row_waves": ceil(n * 8 / SM),
        }
    raise ValueError(f"unknown native stage for {case['kind']}")


def linear(weights, work):
    return sum(coeff * work[name] for name, coeff in weights.items())


def sparse_prefill_work(case):
    window, compressed = sparse_visits(case)
    visits = window + compressed
    work = {"launch": 1.0, "row_waves": ceil(case["b"] * case["q"] * 8 / SM)}
    if case["kind"] == "v4":
        work["kv_visits_k"] = visits / 1000
    else:
        # Mega prefill reads gathered BF16 rows. Repeated visits are logical
        # work, not unique rows or measured memory-controller traffic.
        work["workspace_visit_mb"] = visits * V41_WORKSPACE_BYTES_PER_ROW / 1e6
    return work


def prediction(case, boundary, frozen):
    group = case["cohort"]
    if group.startswith("mqa-"):
        dispatch, _ = mqa_launch(case["b"])
        item = frozen["mqa"][f"{group}/{dispatch}"]
        return {dispatch: linear(item["weights"], mqa_demands(case, item["ramp"]))}
    source_group = frozen.get("service_aliases", {}).get(group, group)
    coeffs = frozen["services"][source_group]
    if case["kind"] == "gated" and boundary == "module":
        from attention_sim.paths.mla import gated_fork as mla_gated_fork

        core = linear(coeffs["core"], demands(case, "core"))
        b, h, p = (case[k] for k in ("b", "heads", "p"))
        result = mla_gated_fork.predict(
            {
                "family": "mla",
                "boundary": "gated_module",
                "q_heads": h,
                "requests": [
                    {"id": str(i), "query_tokens": 1, "past_tokens": p}
                    for i in range(b)
                ],
            },
            core_us=core,
        )
        if result["status"] != "estimated":
            raise ValueError(result["reason"])
        values = result["service_us"]
        return {
            "through_gate_merge": result["latency_us"]
            - values["gate_mul"]
            - values["output_proj"],
            "gate_mul": values["gate_mul"],
            "output_proj": values["output_proj"],
        }
    if case["kind"] == "mla":
        parts = {
            name: linear(coeffs[name], demands(case, name))
            for name in ("current", "history", "merge")
        }
        if boundary == "module":
            b, p, q = (case[k] for k in ("b", "p", "q"))
            baseline = mla_worker_module.predict(
                {
                    "family": "mla",
                    "boundary": "module",
                    "q_heads": 128,
                    "requests": [
                        {"id": str(i), "query_tokens": q, "past_tokens": 0}
                        for i in range(b)
                    ],
                }
            )["service_us"]
            # Service names from the first-prefill worker profile have disjoint
            # producers from the prepared history forward below.
            for name in (
                "input_proj",
                "q_proj",
                "output_proj",
                "dual_norm",
                "rope",
                "kv_update",
            ):
                parts[name] = baseline[name]
            chunk = mla_module._attention(b, 128, q, p, "bf16", "bf16", "context")
            for name in (
                "new_projection",
                "new_concat",
                "history_gather",
                "history_projection",
                "history_concat",
            ):
                parts[name] = chunk[name]
        return parts
    if case["kind"] == "kda" and case["phase"] == "chunk" and boundary == "core":
        # KDA records the aligned checkpoint and any remaining prompt tail as
        # separate scheduler invocations; the last full state block stays private.
        q = case["q"]
        tail = (q - 1) % 16 + 1
        chunks = tuple(x for x in (q - tail, tail) if x)
        return {
            f"core_step_{i}": linear(
                coeffs["core"], demands({**case, "q": count}, "core")
            )
            for i, count in enumerate(chunks)
        }
    weights = coeffs[boundary]
    work = (
        sparse_prefill_work(case)
        if {"kv_visits_k", "workspace_visit_mb"} & weights.keys()
        else demands(case, boundary)
    )
    return {boundary: linear(weights, work)}


def envelope(case, boundary, frozen):
    name = f"{case['cohort']}/{boundary}"
    limits = frozen["verified"].get(name)
    return limits is not None and all(
        limits[key][0] <= case[key] <= limits[key][1] for key in ("b", "q", "p")
    )


def scope(spec):
    """Return None for scopes still owned by the original worker adapter."""
    family = spec.get("family", "dense")
    boundary = spec.get("boundary", "core")
    requests = spec.get("requests", [])
    if not requests or any(
        set(r) != {"id", "query_tokens", "past_tokens"} for r in requests
    ):
        return None
    lengths = {
        (
            integer(r["query_tokens"], "query_tokens"),
            integer(r["past_tokens"], "past_tokens", 0),
        )
        for r in requests
    }
    if len(lengths) != 1:
        return None
    q, p = lengths.pop()
    b = len(requests)
    phase = "decode" if q == 1 else "chunk" if p else "prefill"
    allowed = {
        "family",
        "boundary",
        "execution",
        "requests",
        "phase",
        "target_spec",
        "layout",
        "capture_max_length",
        "kv_dtype",
        "page_size",
    }
    case = dict(b=b, q=q, p=p, phase=phase)
    if family == "dense" and spec.get("kv_heads") == 1 and phase == "decode":
        allowed |= {"q_heads", "kv_heads", "head_dim", "window"}
        if (
            spec.get("q_heads", 32) != 32
            or spec.get("head_dim", 128) != 128
            or spec.get("window", 0)
        ):
            return None
        dtype = spec.get("kv_dtype", "bf16")
        case.update(cohort=f"mqa-{dtype}", kind="dense", cache=dtype, kv_heads=1)
        page = 16
    elif family == "mla" and phase == "chunk":
        allowed |= {"q_heads", "projection_dtype", "prefill_compute_dtype"}
        if (
            spec.get("q_heads", 128) != 128
            or p % 32
            or any(
                spec.get(k, "bf16") != "bf16"
                for k in ("projection_dtype", "prefill_compute_dtype", "kv_dtype")
            )
        ):
            return None
        case.update(cohort="mla-history-chunk", kind="mla")
        page = 32
    elif family == "kda" and phase != "decode":
        allowed.add("heads")
        if spec.get("heads", 96) != 96 or spec.get("kv_dtype", "bf16") != "bf16":
            return None
        case.update(cohort=f"kimi-kda-{phase}", kind="kda", heads=96)
        page = 8192 if phase == "prefill" else 16
    elif family == "dsa":
        allowed |= {"q_heads", "topk", "projection_dtype"}
        h, dtype = spec.get("q_heads", 128), spec.get("kv_dtype", "bf16")
        if (
            spec.get("topk", 2048) != 2048
            or spec.get("projection_dtype", "fp8_block") != "fp8_block"
        ):
            return None
        case.update(
            cohort=f"dsa-{dtype}-h{h}-{phase}", kind="dsa", cache=dtype, heads=h
        )
        page = 64
    elif (
        family == "mla"
        and boundary in ("gated_core", "gated_module")
        and phase == "decode"
    ):
        allowed |= {"q_heads", "position_encoding"}
        if spec.get("q_heads", 96) != 96 or spec.get("kv_dtype", "bf16") != "bf16":
            return None
        if spec.get("position_encoding", "none") != "none":
            return None
        case.update(cohort="kimi-gated-decode", kind="gated", heads=96)
        page, boundary = 32, "core" if boundary == "gated_core" else "module"
    elif family == "deepseek_v41":
        allowed |= {
            "compress_ratio",
            "q_heads",
            "window",
            "swa_cache_dtype",
            "compressed_cache_dtype",
        }
        ratio = spec.get("compress_ratio")
        if (
            ratio not in (0, 1, 2)
            or "kv_dtype" in spec
            or spec.get("q_heads", 64) != 64
            or spec.get("window", 128) != 128
            or spec.get("swa_cache_dtype", "mxfp8") != "mxfp8"
            or spec.get("compressed_cache_dtype", "nvfp4") != "nvfp4"
        ):
            return None
        name = "swa" if not ratio else f"c{ratio}"
        if phase == "chunk" and p % 128:
            return None
        case.update(cohort=f"v41-{name}-{phase}", kind="v41", ratio=ratio)
        page = 128
    elif family == "deepseek_v4":
        allowed.add("variant")
        name = {"swa": "swa", "csa": "c4", "hca": "c128"}.get(spec.get("variant"))
        if name is None or "kv_dtype" in spec:
            return None
        ratio = {"swa": 0, "c4": 4, "c128": 128}[name]
        case.update(cohort=f"v4-{name}-{phase}", kind="v4", ratio=ratio)
        page = 4 if ratio else 64
    else:
        return None
    aliases = {"generation": "decode", "context": "chunk" if p else "prefill"}
    requested = spec.get("phase", phase)
    ids = [r["id"] for r in requests]
    if (
        set(spec) - allowed
        or aliases.get(requested, requested) != phase
        or spec.get("layout", "paged") != "paged"
        or spec.get("capture_max_length", 8192) != 8192
        or spec.get("page_size", page) != page
        or any(not isinstance(i, str) or not i for i in ids)
        or len(ids) != len(set(ids))
    ):
        return None
    return case, boundary, page


def lookup(spec):
    resolved = scope(spec)
    if resolved is None:
        return None
    case, boundary, page = resolved
    frozen = profile()
    if not envelope(case, boundary, frozen):
        return {
            "status": "unsupported",
            "reason": "native worker scope did not pass the independent B200 holdout",
        }
    values = prediction(case, boundary, frozen)
    local = {
        "status": "estimated",
        "latency_us": sum(values.values()),
        "service_us": values,
        "family": spec.get("family", "dense"),
        "boundary": spec.get("boundary", "core"),
        "phase": case["phase"],
        "page_size": page,
        "execution": "vllm_worker",
        "profile_id": frozen["id"],
        "target_spec": "b200",
        "route": case["cohort"],
    }
    target = spec.get("target_spec", "b200")
    if target == "b200":
        return local
    from attention_sim.hardware.migration.worker import scenario

    return scenario(local, case, target)
