"""Select a resource recipe before running a kernel model.

None delegates to a distinct execution protocol or an uncovered shape.
A rejected resource request must never be retried with another estimator.
"""

from collections.abc import Mapping

from attention_sim.paths.deepseek_v4.compressor import VISIBLE_LIMIT
from attention_sim.paths.deepseek_v41 import decode as v41_decode
from attention_sim.paths.delta import recurrent
from attention_sim.paths.dsa import decode_indexer as dsa_indexer
from attention_sim.paths.dsa.prefill_indexer import main_route
from attention_sim.paths.dsa.prefill_indexer_resource import GRAPH_MODE
from attention_sim.paths.mla import worker_expanded as worker_mla_expanded


def resource_request(spec):
    rows = spec.get("requests")
    if not isinstance(rows, (tuple, list)) or not rows or not all(isinstance(r, Mapping) for r in rows):
        return None
    family = spec.get("family", "dense")
    boundary = spec.get("boundary", "core")
    worker = spec.get("execution") == "vllm_worker"
    batch = len(rows)
    q = rows[0].get("query_tokens", 1)
    if type(q) is not int or any(type(r.get("past_tokens", 0)) is not int for r in rows):
        raise ValueError("token counts must be integers")
    past = max(r.get("past_tokens", 0) for r in rows)
    decode = not any(r.get("query_tokens", 1) > 1 for r in rows)
    local = spec.get("target_spec", "b200") == "b200"

    if worker and family == "dense":
        if (
            boundary in ("core", "kv_update")
            and decode
            and spec.get("kv_heads") == 8
            and batch in (1, 4, 8, 16)
        ):
            prepared = dict(spec)
            if prepared.get("kv_dtype") == "fp8":
                prepared["kv_dtype"] = "fp8_e4m3"
            if prepared.get("phase") == "generation":
                prepared["phase"] = "decode"
            return prepared
    elif worker and family == "mla":
        if boundary not in ("core", "forward_mha", "kv_update"):
            return None
        if decode:
            if spec.get("kv_dtype", "bf16") == "bf16":
                return spec
        elif (
            batch in worker_mla_expanded.BATCHES
            and batch * q <= 8192
            and q + past <= worker_mla_expanded.MODEL_LENGTH
            and spec.get("capture_max_length", worker_mla_expanded.MODEL_LENGTH)
            == worker_mla_expanded.MODEL_LENGTH
        ):
            return spec
    elif family == "dsa":
        if boundary == "indexer":
            if decode and not worker:
                return spec
            if not decode and (
                spec.get("graph_mode") == GRAPH_MODE
                or (
                    worker
                    and spec.get("phase") == "prefill"
                    and "topk" not in spec
                    and "projection_dtype" not in spec
                )
            ):
                return dict(spec, phase=spec.get("phase", "prefill"))
        if (
            boundary == "core"
            and not worker
            and spec.get("model") in (None, "resource", "curve")
            and main_route(q) == "sparse_mqa"
        ):
            return {k: v for k, v in spec.items() if k != "model"}
    elif family in recurrent.RECIPES:
        recipe = recurrent.RECIPES[family]
        if worker and spec.get("phase") == "speculative":
            return spec
        if worker and boundary in ("core", "module"):
            if not decode and (batch > 8 or batch * q > 8192):
                return None
            # Older target requests return a lower bound and an interval.
            if (
                "page_size" in spec
                or "capture_max_length" in spec
                or "layout" in spec
                or (not local and "phase" not in spec)
            ):
                return None
            phase = "decode" if decode else "chunk" if past else "prefill"
            return dict(spec, phase=spec.get("phase", phase))
        if boundary == "core" and spec.get("route") in (recipe.route, "native_prefill"):
            if "layout" in spec or "page_size" in spec or "hidden_size" in spec:
                return None
            phase = "decode" if spec["route"] == recipe.route else "chunk" if past else "prefill"
            return dict(spec, phase=spec.get("phase", phase))
    elif family in ("deepseek_v4", "deepseek_v41") and worker and decode and boundary == "module":
        if family == "deepseek_v41" and "mode" in spec:
            return spec
        if family == "deepseek_v4" and spec.get("variant") in ("swa", "csa") and "projection_dtype" in spec:
            return spec
    elif family == "deepseek_v4" and decode and not worker:
        if boundary == "core":
            return spec
        if local and past < VISIBLE_LIMIT:
            if boundary == "indexer" and spec.get("variant") == "csa":
                return spec
            if boundary == "compressor" and spec.get("execution", "full") == "full":
                return {k: v for k, v in spec.items() if k != "execution"}
    elif (
        family == "deepseek_v41"
        and decode
        and boundary == "core"
        and (
            spec.get("topk", v41_decode.TOPK) == v41_decode.TOPK
            and batch <= v41_decode.BATCH_LIMIT
            and past < v41_decode.VISIBLE_LIMIT
            and spec.get("page_size", v41_decode.SWA_PAGE) == v41_decode.SWA_PAGE
        )
    ):
        if worker and ("capture_max_length" in spec or spec.get("phase") == "generation"):
            return None
        return spec
    return None


def runtime_result(spec, result):
    """Expose runtime work counters from the chosen recipe without timing it again."""
    if result["status"] != "estimated":
        return result
    family = result.get("family")
    boundary = result.get("boundary")
    geometry = result.get("geometry", {})
    if family == "dsa" and boundary == "indexer" and result["phase"] == "decode":
        geometry["index_key_bytes"] = geometry["valid_candidates"] * dsa_indexer.KEY_BYTES
    elif family == "dsa" and boundary == "core":
        rows = geometry["batch"] * geometry["query_per_request"]
        result["mapping_work"] = dict(index_slots=rows * spec.get("top_k", 2048))
        result["attention_resources"]["unique_kv_rows"] = result["work"]["unique_kv_bytes"] // (576 * 2)
    elif family == "deepseek_v4" and boundary == "indexer":
        result["search"] = max(geometry["candidates"]) > spec.get("topk", 512)
    elif family == "deepseek_v4" and boundary == "core":
        pairs = 64 * (sum(geometry["window"]) + sum(geometry["compressed"]))
        traffic = result["traffic"]
        result.update(
            core_us=result["latency_us"],
            window_entries=list(geometry["window"]),
            committed_entries=list(geometry.get("committed", geometry["compressed"])),
            splits_per_request=list(geometry["splits"]),
            head_entry_pairs=pairs,
            sink_terms=64 * len(geometry["window"]),
            qk_pv_flops=2048 * pairs,
            swa_pages_touched=geometry["window_pages"],
            compressed_pages_touched=geometry["compressed_pages"],
            data_scale_payload_bytes=traffic["window_payload_bytes"] + traffic["compressed_payload_bytes"],
        )
    elif family == "deepseek_v41" and boundary == "core":
        result["packed_read_bytes"] = geometry["window_payload_bytes"] + geometry["compressed_payload_bytes"]
    elif family == "mla" and boundary == "core" and "stages" in result:
        from attention_sim.paths.mla.worker_expanded import core_stage

        times = {}
        for stage in result["stages"]:
            if core_stage(stage):
                key = "merge" if stage["kind"] == "merge" else stage["segment"]
                times[key] = times.get(key, 0.0) + stage["duration_us"]
        result["service_us"] = times
    return result
