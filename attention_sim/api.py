"""Resource prediction for the B200 fixed, sparse and worker resource models."""

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

from attention_sim.hardware import resource as profiles
from attention_sim.paths.sm100.fixed import requires_paged_simt
from attention_sim.problem import Problem


@dataclass(frozen=True)
class Options:
    trace: bool = False
    service_scale: Mapping[str, float] | None = None
    model: str = "resource"
    solver: str = "reference"


def predict(spec, *, hardware=None, options=None, state=None):
    """Predict the requested prepared or Worker boundary using frozen resource profiles.

    hardware is an optional frozen B200 profile path for the resource model.
    """
    if not isinstance(spec, Mapping):
        return dict(engine="resource", status="invalid", reason="expected a problem mapping")
    unsupported = {"engine": "resource", "status": "unsupported"}
    options = options if options is not None else Options()
    if options.model != "resource":
        raise ValueError("only the resource model is available")
    if options.solver not in ("reference", "exact_fast", "approx_fast"):
        raise ValueError("expected reference, exact_fast or approx_fast solver")
    target = spec.get("target_spec", "b200")
    if not isinstance(target, str) or target not in ("b200", "b300", "dv100p", "dv105"):
        return dict(unsupported, reason="unknown SM100 target")
    if target == "b200" and "target_spec" in spec:
        spec = dict(spec)
        del spec["target_spec"]
    if target != "b200" and spec.get("family") not in ("kda", "gdn"):
        if state is not None or options.service_scale:
            return dict(unsupported, reason="target projection requires an unmodified resource recipe")
        from attention_sim.hardware.migration.resource import project

        source = dict(spec)
        del source["target_spec"]
        baseline = predict(source, hardware=hardware, options=options)
        if baseline["status"] != "estimated":
            return baseline
        return project(source, target, hardware, options, baseline)
    if spec.get("family") in ("kda", "gdn"):
        if options.solver != "reference" or options.service_scale or state is not None:
            return dict(unsupported, reason="KDA/GDN requires the reference resource solver and request-local state")
        from attention_sim.paths.delta import recurrent

        if spec.get("phase") == "speculative":
            from attention_sim.paths.delta import speculative

            return dict(engine="resource", **speculative.predict(spec, profiles.load_resource(hardware), trace=options.trace))
        if spec.get("boundary") == "module":
            from attention_sim.paths.delta import module as delta_module

            return dict(engine="resource", **delta_module.predict(spec, profiles.load_resource(hardware), trace=options.trace))
        if spec.get("phase") in ("prefill", "chunk") or spec.get("route") == "native_prefill":
            from attention_sim.paths.delta import chunk

            return dict(engine="resource", **chunk.predict(spec, profiles.load_resource(hardware), trace=options.trace))
        return dict(engine="resource", **recurrent.predict(spec, profiles.load_resource(hardware), trace=options.trace))
    if spec.get("family") == "deepseek_v41":
        if options.solver != "reference" or options.service_scale or state is not None:
            return dict(unsupported, reason="V4.1 requires the reference resource solver")
        from attention_sim.paths.deepseek_v41 import decode as v41_decode

        if spec.get("boundary") == "swa_replay":
            from attention_sim.paths.deepseek_v41 import replay as v41_replay

            return dict(engine="resource", **v41_replay.predict(spec, profiles.load_resource(hardware), trace=options.trace))
        if spec.get("boundary") == "module":
            from attention_sim.paths.deepseek_v41 import worker_module as v41_worker_module

            return dict(engine="resource", **v41_worker_module.predict(spec, profiles.load_resource(hardware), trace=options.trace))
        if spec.get("boundary") == "compressor":
            from attention_sim.paths.deepseek_v41 import compressor as v41_compressor

            return dict(engine="resource", **v41_compressor.predict(spec, profiles.load_resource(hardware), trace=options.trace))
        if spec.get("boundary") == "indexer":
            from attention_sim.paths.deepseek_v41 import indexer as v41_indexer

            return dict(engine="resource", **v41_indexer.predict(spec, profiles.load_resource(hardware), trace=options.trace))
        return dict(engine="resource", **v41_decode.predict(spec, profiles.load_resource(hardware), trace=options.trace))
    if spec.get("family") == "deepseek_v4":
        if options.solver != "reference" or options.service_scale or state is not None:
            return dict(unsupported, reason="V4.0 decode requires the reference resource solver")
        from attention_sim.paths.deepseek_v4 import decode as v4_decode

        resource = profiles.load_resource(hardware)
        try:
            if spec.get("boundary") == "module":
                from attention_sim.paths.deepseek_v4 import worker_module as v4_worker_module

                return dict(engine="resource", **v4_worker_module.predict(spec, resource, trace=options.trace))
            if spec.get("boundary") == "compressor":
                from attention_sim.paths.deepseek_v4 import compressor as v4_compressor

                compressor = v4_compressor.load_profile(resource)
                return dict(engine="resource", **v4_compressor.predict(
                    spec, resource, compressor, trace=options.trace))
            if spec.get("variant") == "csa" and spec.get("boundary") == "indexer":
                from attention_sim.paths.deepseek_v4 import csa_indexer as v4_csa_indexer
                from attention_sim.paths.dsa import decode_indexer as dsa_indexer

                shared = dsa_indexer.load_indexer_profile(resource)
                csa_indexer = v4_csa_indexer.load_profile(resource, shared)
                return dict(engine="resource", **v4_csa_indexer.predict(
                    spec, resource, shared, csa_indexer, trace=options.trace))
            profile = v4_decode.load_decode_profile(resource)
            if spec.get("variant") == "csa":
                from attention_sim.paths.deepseek_v4 import csa as v4_csa

                csa = v4_csa.load_csa_profile(resource, profile)
                return dict(engine="resource", **v4_csa.predict(spec, resource, profile, csa, trace=options.trace))
        except FileNotFoundError:
            return dict(unsupported, reason="V4.0 decode has no verified resource profile")
        return dict(engine="resource", **v4_decode.predict(spec, resource, profile, trace=options.trace))
    if spec.get("family") == "dsa" and spec.get("boundary") == "indexer":
        if options.solver != "reference" or options.service_scale or state is not None:
            return dict(unsupported, reason="the DSA indexer requires the reference resource solver")
        from attention_sim.paths.dsa import decode_indexer as dsa_indexer

        resource = profiles.load_resource(hardware)
        if spec.get("phase") == "prefill":
            from attention_sim.paths.dsa import prefill_indexer_resource as dsa_prefill_indexer

            try:
                profile = dsa_prefill_indexer.load_prefill_profile(resource)
            except FileNotFoundError:
                return dict(unsupported, reason="the DSA prefill indexer has no verified resource profile")
            return dict(engine="resource", **dsa_prefill_indexer.predict(spec, resource, profile, trace=options.trace))
        try:
            profile = dsa_indexer.load_indexer_profile(resource)
        except FileNotFoundError:
            return dict(unsupported, reason="the DSA indexer has no verified resource profile")
        return dict(engine="resource", **dsa_indexer.predict(spec, resource, profile, trace=options.trace))
    if spec.get("execution") == "vllm_worker":
        if options.solver != "reference" or options.service_scale or state is not None:
            return dict(unsupported, reason="worker decode requires the reference resource solver and accepts cache state in the spec")
        from attention_sim.paths.dense import paged as worker_paged
        from attention_sim.paths.dense import paged_fp8 as worker_paged_fp8
        from attention_sim.paths.mla import worker_bf16 as worker_mla
        from attention_sim.paths.mla import worker_expanded as worker_mla_expanded

        resource = profiles.load_resource(hardware)
        if spec.get("family") == "mla":
            phase = spec.get("phase")
            requests = spec.get("requests")
            expanded = phase in ("prefill", "context", "chunk") or any(
                isinstance(r, Mapping) and type(r.get("query_tokens")) is int and r["query_tokens"] > 1
                for r in (requests if isinstance(requests, (list, tuple)) else ())
            )
            if expanded and spec.get("kv_dtype") in ("fp8", "fp8_e4m3"):
                from attention_sim.paths.mla import expanded_fp8

                result = expanded_fp8.predict(spec, resource, trace=options.trace)
                if result["status"] == "estimated":
                    result["validation_scope"] = "native_worker_expanded_fp8"
                return dict(engine="resource", **result)
            if expanded:
                worker = worker_mla_expanded
            else:
                if spec.get("kv_dtype")=="fp8_e4m3":
                    return dict(unsupported, reason="worker decode has no verified resource profile")
                worker=worker_mla
        else:
            worker = worker_paged_fp8 if spec.get("kv_dtype") == worker_paged_fp8.FORMAT else worker_paged
        try:
            profile = (worker.release_profile(resource) if worker is worker_mla_expanded else worker.load_worker_profile(resource))
        except FileNotFoundError:
            return dict(unsupported, reason="worker decode has no verified resource profile")
        if worker is worker_paged_fp8:
            profile = dict(profile, memory_service_scale=1.0)
        result = worker.predict(spec, resource, profile, trace=options.trace)
        if worker is worker_paged_fp8 and result.get("boundary") == "core":
            result["memory_policy"] = "shared_transport"
        if result["status"] == "estimated" and "validation_scope" not in result:
            traffic = result["traffic"]
            if result["boundary"] == "kv_update":
                scope = "native_worker_writer" if profile.get("writer_pass") else "detached_writer_diagnostic"
            elif worker is not worker_mla and traffic["kv_requested_bytes"] != traffic["unique_kv_bytes"]:
                scope = "shared_pages_scenario"
            elif result["cache_assumption"] in ("warm", "cold"):
                scope = "isolated_cache_control"
            else:
                scope = "native_worker_core"
            result["validation_scope"] = scope
        return dict(engine="resource", **result)
    if options.solver != "reference" and spec.get("family", "dense") != "dense":
        return dict(unsupported, reason="fast solver requires the fixed dense resource recipe")
    if spec.get("family") == "dsa" and state is None:
        from attention_sim.paths.dsa.execute import predict_sparse

        return dict(engine="resource", **predict_sparse(spec, hardware, options))
    if (spec.get("family", "dense") != "dense" or spec.get("dtype", "bf16") != "bf16"
            or spec.get("boundary", "core") != "core" or state is not None):
        return dict(unsupported, reason="requires a prepared dense BF16 core")
    try:
        problem = Problem.parse(spec)
    except (ValueError, KeyError, TypeError) as error:
        return dict(engine="resource", status="invalid", reason=str(error))
    if requires_paged_simt(problem):
        return dict(unsupported, reason="requires the contiguous fixed SM100 CUTLASS recipe")
    scales = options.service_scale or {}
    if (set(scales) - {"setup", "copy_mma_handoff", "online_softmax", "memory_tier"}
            or any(not isfinite(x) or x < 0 for x in scales.values())):
        raise ValueError("expected nonnegative scales for fixed compound services")
    from attention_sim.paths.dense.fixed import predict_dense

    result = predict_dense(problem, profiles.dense_profile(hardware), trace=options.trace, service_scale=scales,
                           solver=options.solver)
    return dict(engine="resource", **result)
