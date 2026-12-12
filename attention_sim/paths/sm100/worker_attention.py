"""B200 worker core services calibrated on prepared native kernels."""

from functools import lru_cache
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.problem import integer


PROFILE = "worker_attention.json"
CAPTURE = 8192
B200_SMS = 148
B200_L2_BYTES = 132644864


@lru_cache(maxsize=1)
def profile():
    return read_profile(PROFILE)


def features(case):
    b, q, p = (case[name] for name in ("b", "q", "p"))
    k = p + q
    if case["kind"] == "kda":
        return {"startup": 1.0, "state_mb": 2 * b * 96 * 128**2 * 4 / 1e6}
    if case["kind"] == "gdn":
        tokens = b * q
        tiles = b * 32 * ceil(q / 64)
        state_bytes = 2 * b * 32 * 128**2 * 4
        return {
            "startup": 1.0,
            "state_mb": state_bytes / 1e6,
            "state_waves": ceil(b * 32 / B200_SMS),
            "tokens_k": tokens / 1e3,
            "tile_waves": ceil(tiles / B200_SMS),
        }

    g = case["kv_heads"]
    width = 1 if case["cache"] == "fp8" else 2
    kv_bytes = b * ceil(k / 16) * (16 * 2 * 128 * g * width + 4)
    if case["phase"] == "decode":
        return {
            "startup": 1.0,
            "cache_mb": min(kv_bytes, B200_L2_BYTES) / 1e6,
            "hbm_mb": max(0, kv_bytes - B200_L2_BYTES) / 1e6,
            "key_chunks": ceil(k / 256),
        }
    causal_pairs = b * q * (p + (q + 1) / 2)
    tiles = b * 32 * ceil(q / 256)
    values = {
        "startup": 1.0,
        "cache_mb": kv_bytes / 1e6,
        "attention_gflop": 4 * 32 * 128 * causal_pairs / 1e9,
        "tile_waves": ceil(tiles / B200_SMS),
    }
    if case["phase"] == "chunk":
        values["critical_key_tiles"] = ceil(k / 128)
    return values


def service_key(case):
    phase = case["phase"]
    if case["kind"] == "kda":
        return "kda-decode"
    if case["kind"] == "gdn":
        if phase == "decode":
            return "gdn-packed"
        # One sequence uses the CP segmented kernel, multiple sequences use
        # the batched chunked kernel on the local FlashInfer build.
        return "gdn-prompt-single" if case["b"] == 1 else "gdn-prompt-batched"
    return f"dense-{case['kv_heads']}-{case['cache']}-{phase}"


def cohort_key(case):
    if case["kind"] == "gdn":
        return f"gdn-{case['phase']}"
    return service_key(case)


def gdn_chunk_parts(query_tokens):
    # The align-mode scheduler caches the state at the last full checkpoint
    # strictly before the prompt end, then executes the remaining suffix.
    suffix = (query_tokens - 1) % 16 + 1
    return (query_tokens - suffix, suffix) if query_tokens > suffix else (suffix,)


def worker_block_size(family, phase):
    return CAPTURE if family in {"gdn", "kda"} and phase != "chunk" else 16


def estimate(case, frozen):
    key = service_key(case)
    if key == "gdn-packed":
        from attention_sim.paths.delta import gdn_packed

        return gdn_packed.predict(
            {
                "family": "gdn",
                "route": "packed_decode",
                "boundary": "core",
                "heads": 32,
                "requests": [
                    {"id": str(i), "past_tokens": case["p"]} for i in range(case["b"])
                ],
            }
        )
    weights = frozen["services"].get(key)
    if weights is None:
        return {
            "status": "unsupported",
            "reason": f"no independent kernel calibration for {key}",
        }
    if case["kind"] == "gdn" and case["phase"] == "chunk":
        inputs = [features({**case, "q": q}) for q in gdn_chunk_parts(case["q"])]
    else:
        inputs = [features(case)]
    times = {
        key: weight * sum(v[key] for v in inputs) for key, weight in weights.items()
    }
    return {
        "status": "estimated",
        "latency_us": sum(times.values()),
        "service_us": times,
        "new_calibrated_parameters": len(weights),
    }


def predict(spec):
    family = spec.get("family", "dense")
    if (
        spec.get("boundary", "core") != "core"
        or family not in {"dense", "gdn", "kda"}
    ):
        return {
            "status": "unsupported",
            "reason": "worker family, timing boundary or target is unvalidated",
        }
    common = {
        "family",
        "boundary",
        "execution",
        "requests",
        "phase",
        "target_spec",
        "layout",
        "capture_max_length",
        "page_size",
    }
    allowed = common | (
        {"q_heads", "kv_heads", "kv_dtype", "head_dim", "window"}
        if family == "dense"
        else {"heads"}
    )
    if set(spec) - allowed:
        raise ValueError("unknown worker attention field")
    requests = spec["requests"]
    if not requests or any(
        set(r) != {"id", "query_tokens", "past_tokens"} for r in requests
    ):
        raise ValueError("expected requests with ids and query/history lengths")
    ids = [r["id"] for r in requests]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("worker requests need distinct nonempty ids")
    lengths = {
        (
            integer(r["query_tokens"], "query_tokens"),
            integer(r["past_tokens"], "past_tokens", 0),
        )
        for r in requests
    }
    if len(lengths) != 1:
        return {
            "status": "unsupported",
            "reason": "worker panel covers uniform query/history lengths",
        }
    q, p = lengths.pop()
    b = len(requests)
    phase = "decode" if q == 1 else "chunk" if p else "prefill"
    phase_alias = {"generation": "decode", "context": "prefill" if not p else "chunk"}
    chosen = spec.get("phase", phase)
    if phase_alias.get(chosen, chosen) != phase:
        raise ValueError("phase disagrees with query/history geometry")
    block_size = worker_block_size(family, phase)
    if (
        b > 16
        or (phase == "decode" and not 1 <= p <= CAPTURE - 2)
        or (phase != "decode" and (q > 4096 or p + q > CAPTURE or b * q > 32768))
        or (phase == "chunk" and p % 16)
        or spec.get("capture_max_length", CAPTURE) != CAPTURE
        or spec.get("page_size", block_size) != block_size
        or spec.get("layout", "paged") != "paged"
    ):
        return {
            "status": "unsupported",
            "reason": "worker geometry or cache configuration is outside the panel",
        }
    case = dict(kind=family, phase=phase, b=b, q=q, p=p)
    if family == "dense":
        g, cache = spec.get("kv_heads"), spec.get("kv_dtype", "bf16")
        if (
            g not in (1, 8, 32)
            or cache not in ("bf16", "fp8")
            or spec.get("q_heads", 32) != 32
            or spec.get("head_dim", 128) != 128
            or spec.get("window", 0)
        ):
            return {
                "status": "unsupported",
                "reason": "worker uses dense causal H32/D128 without a window",
            }
        case.update(kv_heads=g, cache=cache)
    elif family == "kda" and (phase != "decode" or spec.get("heads", 96) != 96):
        return {
            "status": "unsupported",
            "reason": "K3 worker holdout covers 96-head non-speculative decode",
        }
    elif family == "gdn" and spec.get("heads", 32) != 32:
        return {
            "status": "unsupported",
            "reason": "Qwen3.5 worker fixture uses 16 key and 32 value heads",
        }
    elif family == "gdn" and phase != "decode" and not 32 <= q <= 512:
        return {
            "status": "unsupported",
            "reason": "Qwen3.5 worker prompt panel covers 32 to 512 new tokens",
        }
    frozen = profile()
    if cohort_key(case) not in frozen["verified"]:
        return {
            "status": "unsupported",
            "reason": "worker kernel service has not passed its local holdout",
        }
    result = estimate(case, frozen)
    local = {
        **result,
        "profile_ids": {**result.get("profile_ids", {}), "worker_core": frozen["id"]},
        "family": family,
        "boundary": "core",
        "execution": "vllm_worker",
        "target_spec": "b200",
        "route": service_key(case),
        "phase": phase,
        "page_size": block_size,
    }
    target = spec.get("target_spec", "b200")
    if target == "b200" or result["status"] != "estimated":
        return local
    from attention_sim.hardware.migration.worker import scenario

    return scenario(local, case, target)
