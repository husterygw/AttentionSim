"""CPU entry point for the local vLLM layer from prepared BF16 Q/K/V."""

from attention_sim.hardware.loader import (
    load,
    page_profile,
    paired_profile,
    read_profile,
)
from attention_sim.microarch import decode_io, grouped_merge, page_pipeline, paired_split
from attention_sim.paths import sm100 as bf16
from attention_sim.paths.sm100 import fp8_kv
from attention_sim.problem import Problem


def predict(
    spec,
    profile_path=None,
    runtime_path=None,
    sm_budget=None,
    *,
    decode_io_profile=None,
):
    from attention_sim import predict as predict_resource
    from attention_sim.routing import resource_request, runtime_result

    if all(x is None for x in (profile_path, runtime_path, sm_budget, decode_io_profile)):
        request = resource_request(spec)
        if request is not None:
            return runtime_result(request, predict_resource(request))
    if spec.get("execution") == "vllm_worker":
        from attention_sim.paths.sm100 import worker_attention, worker_attention_services

        if any(value is not None for value in (profile_path, runtime_path, sm_budget, decode_io_profile)):
            raise ValueError("vLLM worker execution uses fixed local hardware services")
        native = worker_attention_services.lookup(spec)
        if native is not None:
            return native
        if spec.get("family") != "mla" or spec.get("boundary") != "module":
            return worker_attention.predict(spec)
    geometry = {"layout": "paged", "page_size": 64, **spec}
    if geometry.get("family") in ("kda", "gdn"):
        from attention_sim.paths.delta import prepared as delta

        if any(x is not None for x in (profile_path, sm_budget, decode_io_profile)):
            raise ValueError("delta core requires fixed FLA hardware services")
        if geometry.get("route") == "packed_decode" and geometry["family"] == "gdn":
            from attention_sim.paths.delta import gdn_packed

            return gdn_packed.predict(geometry, runtime_path)
        if geometry.get("route") == "native_prefill":
            from attention_sim.paths.delta import prompt as delta_prompt

            return delta_prompt.predict(geometry, runtime_path)
        if geometry["family"] == "kda" and geometry.get("route") == "native_fused":
            from attention_sim.paths.delta import kda_fused

            return kda_fused.predict(geometry, runtime_path)
        if geometry.get("cache") == "rotating":
            from attention_sim.paths.delta import cache as delta_cache

            return delta_cache.predict(geometry, runtime_path)
        if geometry.get("route") == "speculative":
            from attention_sim.paths.delta import draft as delta_draft

            return delta_draft.predict(geometry, runtime_path)
        return delta.predict(geometry, runtime_path)
    if geometry.get("family") == "deepseek_v41":
        from attention_sim.paths.deepseek_v41 import prepared_decode as v41

        if sm_budget is not None or decode_io_profile is not None:
            raise ValueError("V4.1 requires the fixed native schedule")
        if geometry.get("boundary") == "candidate_blocks":
            if profile_path:
                raise ValueError("candidate blocks use the default hardware profile")
            from attention_sim.paths.deepseek_v41 import candidates as v41_candidates

            return v41_candidates.predict(geometry, runtime_path)
        for name, expected in (
            ("q_heads", 64),
            ("window", 128),
            ("cache", "hot"),
            ("swa_cache_dtype", "mxfp8"),
            ("compressed_cache_dtype", "nvfp4"),
        ):
            if name in geometry and geometry.pop(name) != expected:
                raise ValueError(f"V4.1 prepared core requires {name}={expected}")
        if "cache_dtype" in geometry:
            raise ValueError(
                "specify V4.1 swa_cache_dtype and compressed_cache_dtype separately"
            )
        if "variant" in geometry:
            raise ValueError("V4.1 selects the cache by compress_ratio")
        if any(r.get("query_tokens", 1) > 1 for r in geometry["requests"]):
            if profile_path:
                raise ValueError("V4.1 prefill uses fixed base services")
            from attention_sim.paths.deepseek_v41 import swa as v41_swa

            return v41_swa.predict(geometry, runtime_path)
        return v41.predict(geometry, profile_path, runtime_path)
    if geometry.get("family") == "context_parallel":
        from attention_sim.paths.parallel import cp

        if any(x is not None for x in (profile_path, sm_budget, decode_io_profile)):
            raise ValueError("incompatible CP hardware overrides")
        if geometry.get("boundary") == "distributed_core":
            from attention_sim.paths.parallel import cp_attention

            return cp_attention.predict(geometry, runtime_path)
        if geometry.get("boundary") == "dcp_head_scatter":
            from attention_sim.paths.parallel import dcp_exchange

            return dcp_exchange.predict(geometry, runtime_path)
        return cp.predict(geometry, runtime_path)
    if geometry.get("family") == "deepseek_v4":
        if geometry.get("boundary") == "indexer":
            if any(x is not None for x in (profile_path, sm_budget, decode_io_profile)):
                raise ValueError("CSA indexer uses the default hardware services")
            from attention_sim.paths.deepseek_v4 import indexer as v4_indexer

            return v4_indexer.predict(geometry, runtime_path)
        if geometry.get("boundary") == "module":
            from attention_sim.paths.deepseek_v4 import module_interval as v4_module_interval

            if any(x is not None for x in (profile_path, sm_budget, decode_io_profile)):
                raise ValueError("V4 module requires the fixed native schedule")
            return v4_module_interval.predict(geometry, runtime_path)
        if geometry.get("boundary") == "compressor":
            from attention_sim.paths.deepseek_v4 import compressor_timing

            if any(x is not None for x in (profile_path, sm_budget, decode_io_profile)):
                raise ValueError("compressor requires the default hardware services")
            from attention_sim.paths.deepseek_v4.prepared_compressor import workload

            if geometry.get("variant") in ("hca", "csa"):
                tokens, _, _, _ = workload(
                    geometry["requests"], 128 if geometry["variant"] == "hca" else 4
                )
                if len(geometry["requests"]) > 128 or tokens > 512:
                    return dict(
                        status="unsupported",
                        reason="compressor probe envelope: up to 128 requests and 512 query tokens",
                    )
            return compressor_timing.predict(geometry, runtime_path)
        from attention_sim.paths.deepseek_v4 import prepared_decode as v4_decode

        if sm_budget is not None or decode_io_profile is not None:
            raise ValueError("V4 decode uses the native B200 schedule")
        if geometry.get("variant") == "csa" or any(
            r.get("query_tokens", 1) > 1 for r in geometry["requests"]
        ):
            from attention_sim.paths.deepseek_v4 import lengths as v4_lengths

            return v4_lengths.predict(geometry, profile_path, runtime_path)
        return v4_decode.predict(geometry, profile_path, runtime_path)
    if geometry.get("family") == "dsa":
        from attention_sim.paths.dsa import indexer as dsa_indexer

        if decode_io_profile is not None or sm_budget is not None:
            raise ValueError("DSA requires the default B200 execution budget")
        if geometry.get("boundary") == "module":
            if any(r.get("query_tokens", 1) != 1 for r in geometry["requests"]):
                from attention_sim.paths.dsa import prefill_module as dsa_prefill_module

                return dsa_prefill_module.predict(geometry, profile_path, runtime_path)
            from attention_sim.paths.dsa import module as dsa_module

            return dsa_module.predict(geometry, profile_path, runtime_path)
        if geometry.get("boundary") == "core":
            from attention_sim.paths.dsa import prefill_core as dsa_prefill_core

            return dsa_prefill_core.predict(geometry, profile_path, runtime_path)
        if geometry.get("boundary") == "physical_sparse_core":
            if profile_path is not None:
                raise ValueError(
                    "physical sparse core uses fixed base hardware services"
                )
            from attention_sim.paths.dsa import reuse as dsa_reuse

            return dsa_reuse.predict(geometry, runtime_path)
        if geometry.get("boundary") == "sparse_core":
            from attention_sim.paths.dsa import sparse_core as dsa_sparse_core

            return dsa_sparse_core.predict(geometry, profile_path, runtime_path)
        if any(r.get("query_tokens", 1) != 1 for r in geometry["requests"]):
            from attention_sim.paths.dsa import prefill_indexer as dsa_prefill_indexer

            return dsa_prefill_indexer.predict(geometry, profile_path, runtime_path)
        return dsa_indexer.predict(geometry, profile_path, runtime_path)
    if geometry.get("family") == "mla":
        from attention_sim.paths.mla import decode as mla

        if decode_io_profile is not None:
            raise ValueError("dense decode overrides do not apply to MLA")
        if geometry.get("service_model") == "compact":
            from attention_sim.paths.mla import compact as mla_compact

            if profile_path is not None or runtime_path is not None:
                raise ValueError("compact MLA uses fixed profiles")
            geometry.pop("service_model")
            return mla_compact.predict(geometry, sm_budget)
        if geometry.get("boundary") == "module":
            from attention_sim.paths.mla import module as mla_module

            if any(x is not None for x in (profile_path, runtime_path, sm_budget)):
                raise ValueError("MLA module uses fixed hardware profiles")
            execution = geometry.pop("execution", "isolated")
            if execution == "vllm_worker":
                from attention_sim.paths.mla import worker_module as mla_worker_module

                return mla_worker_module.predict(dict(geometry, page_size=spec.get("page_size", 32)))
            if execution != "isolated":
                raise ValueError("unknown MLA module execution mode")
            protocol = geometry.pop("projection_protocol", "local")
            if geometry.get("target_spec") in ("dv100p", "dv105") and protocol in (
                "local",
                "native",
                "library",
                "resident",
            ):
                from attention_sim.paths.mla import target as mla_target

                return mla_target.bound(mla_module.predict(geometry, local=protocol=="local"), geometry)
            if protocol == "local":
                # Current vLLM uses a separate activation quantizer and scale pack.
                # The historical resident and DeepGEMM corrections target 0.24.
                return mla_module.predict(geometry, local=True)
            if protocol == "native":
                from attention_sim.paths.mla import deepgemm as mla_deepgemm

                return mla_deepgemm.predict(geometry)
            if protocol == "resident":
                from attention_sim.paths.mla import resident as mla_resident

                return mla_resident.predict(geometry)
            if protocol != "library":
                raise ValueError("unknown MLA projection protocol")
            return mla_module.predict(geometry)
        if (
            geometry.get("boundary") == "gated_module"
            and geometry.get("fork_model") == "shared"
        ):
            from attention_sim.paths.mla import gated_fork as mla_gated_fork

            if any(x is not None for x in (profile_path, runtime_path, sm_budget)):
                raise ValueError("K3 fork uses fixed native services")
            geometry.pop("fork_model")
            return mla_gated_fork.predict(geometry)
        if geometry.get("boundary") == "gated_module":
            from attention_sim.paths.mla import gated as mla_gated

            if sm_budget is not None:
                raise ValueError(
                    "gated_module uses the native single-rank launch budget"
                )
            return mla_gated.predict(geometry, profile_path, runtime_path)
        if any(r.get("query_tokens", 1) != 1 for r in geometry["requests"]):
            from attention_sim.paths.mla import prefill as mla_prefill

            if sm_budget is not None:
                raise ValueError("SM budget override applies to MLA decode only")
            if any(r.get("past_tokens", 0) for r in geometry["requests"]):
                from attention_sim.paths.mla import chunk as mla_chunk

                return mla_chunk.predict(geometry, profile_path, runtime_path)
            if (
                runtime_path is None
                or "prefill_compute_dtype" in geometry
                or geometry.get("kv_dtype", "bf16") != "bf16"
                or geometry.get("boundary", "core") != "core"
            ):
                from attention_sim.paths.mla import prefill_precision as mla_prefill_precision

                return mla_prefill_precision.predict(
                    geometry, profile_path, runtime_path
                )
            return mla_prefill.predict(geometry, profile_path, runtime_path)
        if geometry.get("boundary") == "projected_decode":
            from attention_sim.paths.mla import projected as mla_projected

            if sm_budget is not None:
                raise ValueError("SM budget override requires the standalone MLA core")
            return mla_projected.predict(geometry, profile_path, runtime_path)
        if geometry.get("kv_dtype") in ("fp8", "fp8_e4m3"):
            from attention_sim.paths.mla import fp8 as mla_fp8

            if sm_budget is not None:
                raise ValueError("FP8 MLA SM-budget interventions are unvalidated")
            return mla_fp8.predict(geometry, profile_path, runtime_path)
        result = mla.predict(geometry, profile_path, runtime_path)
        if result["status"] == "estimated":
            if result["schedule"]["status"] == "hypothesis":
                scope = "legacy MLA schedule; original holdout targets unmet"
            elif (
                runtime_path is None
                or result["profile_id"] == read_profile("mla_worker.json")["id"]
            ):
                scope = "B200 BF16 prepared MLA core; validated on 48 independent uniform warm decode shapes"
            else:
                scope = "custom B200 MLA profile; release validation does not cover this profile"
            result["validation_scope"] = scope
        if sm_budget is not None and result["status"] == "estimated":
            alternative = mla.predict(geometry, profile_path, runtime_path, sm_budget)
            result["schedule_comparison"] = dict(
                launch_sm_budget=sm_budget,
                predicted_splits=alternative["schedule"]["splits"],
                core_us=alternative["core_us"],
                delta_us=alternative["core_us"] - result["core_us"],
            )
        return result
    dtype = geometry.pop("kv_dtype", "bf16")
    problem = Problem.parse(geometry)
    base = load(profile_path)
    if dtype in ("fp8", "fp8_e4m3"):
        waves = bf16.runtime_profile()
        fp8 = fp8_kv.load(runtime_path)
        result = fp8_kv.predict_runtime(problem, base, waves, fp8)
    elif dtype == "bf16":
        waves = bf16.runtime_profile(runtime_path)
        result = bf16.predict_runtime(problem, base, waves)
    else:
        raise ValueError("supported KV storage: bf16, fp8_e4m3")
    explicit = dtype == "bf16" and decode_io_profile not in (None, "baseline")
    candidate = read_profile("decode_io.json", decode_io_profile) if explicit else None

    def apply_cluster(plan):
        plan = grouped_merge.apply(plan, shape, precision, waves)
        if (
            dtype != "bf16"
            or plan.get("merge") != "cluster"
            or decode_io_profile == "baseline"
        ):
            return plan
        profile = candidate if explicit else paired_profile()
        if not explicit and waves["id"] != profile["waves_id"]:
            return plan
        ring = profile if profile.get("kind") == "page_pipeline" else None
        if ring is not None:
            profile = paired_profile()
        elif (
            not explicit
            and shape[3] + shape[4] >= 8192
            and (shape[0] * shape[2], plan["splits"]) in ((32, 2), (32, 4), (64, 2))
        ):
            ring = page_profile()
        model = paired_split if profile.get("kind") == "paired_split" else decode_io
        result = model.estimate(plan, shape, problem.window or 0, base, waves, profile)
        if ring is not None:
            result = page_pipeline.estimate(
                result, shape, problem.window or 0, base, waves, ring
            )
        if "io_diagnostics" not in result and "page_diagnostics" not in result:
            return dict(result, decode_io_status="baseline") if explicit else result
        if model is paired_split:
            cfg = result["merge_config"]
            key = f"{cfg['groups']}/{result['q_tile']}/{result['splits']}"
            heads = sorted(map(int, profile["merge_us"].get(key, {})))
            if heads and heads[0] <= cfg["heads_per_group"] <= heads[-1]:
                result = dict(
                    result,
                    merge_profile_id=profile["id"],
                    merge_config=dict(
                        cfg,
                        group_range=[cfg["groups"]] * 2,
                        head_range=[heads[0], heads[-1]],
                    ),
                )
        if "page_diagnostics" in result:
            # The active critical path and the reported data-access service must agree.
            page = result["page_diagnostics"]
            old_io = result.get("io_diagnostics", {})
            result = dict(
                result,
                io_profile_id=ring["id"],
                io_diagnostics=dict(
                    groups=plan["merge_config"]["groups"],
                    splits=result["splits"],
                    valid_tokens=shape[3] + shape[4],
                    startup_us=result["service_us"]["startup"],
                    merge_us=result["service_us"]["reduction"],
                    **page,
                ),
            )
            if "startup_anchor_us" in old_io:
                result["io_diagnostics"]["startup_anchor_us"] = old_io[
                    "startup_anchor_us"
                ]
                result["io_diagnostics"]["setup_delta_us"] = old_io["setup_delta_us"]
        return dict(result, decode_io_status="calibrated")

    if result.get("route") == "trtllm_gen_decode":
        request = problem.requests[0]
        shape = [
            len(problem.requests),
            problem.heads,
            problem.kv_heads,
            request.query,
            request.past,
        ]
        precision = "bf16" if dtype == "bf16" else "fp8"
        result = apply_cluster(result)
    if sm_budget is not None:
        if result.get("route") != "trtllm_gen_decode":
            raise ValueError(
                "launch budget comparison requires a supported vLLM decode"
            )
        if dtype == "bf16":
            other = bf16.estimate(shape, problem.window or 0, base, waves, sm_budget)
        else:
            other = fp8_kv.estimate(
                shape, problem.window or 0, base, waves, fp8, sm_budget
            )
        other = apply_cluster(other)
        result["schedule_comparison"] = dict(
            launch_sm_budget=sm_budget,
            predicted_splits=other["splits"],
            core_us=other["core_us"],
            delta_us=other["core_us"] - result["core_us"],
        )
        if "page_diagnostics" in other:
            result["schedule_comparison"]["page_diagnostics"] = other[
                "page_diagnostics"
            ]
    return result
