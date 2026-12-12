"""E4M3 TRTLLM-gen resource route for the B200 GQA worker."""

from dataclasses import replace
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.paths.dense import paged as bf16
from attention_sim.paths.sm100 import runtime_profile
from attention_sim.solvers.resource import solve

FORMAT = "fp8_e4m3"
PROFILE = "worker_paged_decode_fp8.json"
RECIPE_PREFIX = "fmhaSm100fKernel_QkvE4m3OBfloat16H128PagedKvCausalP16"
TOKEN_BYTES = 2 * bf16.KV_HEADS * bf16.DIM
PAGE_BYTES = bf16.PAGE * TOKEN_BYTES


def load_worker_profile(hardware, path=None):
    profile = read_profile(PROFILE, path)
    if (profile.get("kind"), profile.get("base_id"), profile.get("waves_id")) != (
        "b200_worker_paged_fp8_gqa", hardware["id"], runtime_profile()["id"],
    ):
        raise ValueError("incompatible FP8 TRTLLM worker resource profile")
    return profile


def traffic(case, hardware, measured):
    unique = len({page for row in case.pages for page in row}) * PAGE_BYTES
    page_count = sum(map(len, case.pages))
    requested = page_count * PAGE_BYTES
    retained = 0
    if case.cache == "after_kv_write":
        retained = case.batch * TOKEN_BYTES
    elif case.cache == "warm" and unique <= hardware["inventory"]["l2_bytes"]:
        retained = min(unique, measured["resident_kv_bytes"])
    hbm = unique - retained
    return dict(page_table_read_bytes=page_count * 4, kv_requested_bytes=requested, unique_kv_bytes=unique,
                assumed_l2_resident_bytes=retained, estimated_hbm_kv_read_bytes=hbm,
                estimated_l2_service_bytes=requested + hbm * measured["l2_miss_requests_per_byte"])


def predict(spec, hardware, profile, *, trace=False):
    if spec.get("kv_dtype") != FORMAT:
        return dict(status="unsupported", reason="expected E4M3 KV storage")
    try:
        case = bf16.spec_shape(dict(spec, kv_dtype="bf16"))
    except (KeyError, TypeError, ValueError) as error:
        return dict(status="unsupported", reason=str(error))
    batch = str(case.batch)
    path = profile["dispatch"].get(batch)
    if path is None:
        return dict(status="unsupported", reason="batch has no matched FP8 TRTLLM-gen dispatch evidence")
    common = dict(status="estimated", execution="vllm_worker", boundary=case.boundary, backend="FLASHINFER",
                  recipe="trtllm_gen_fp8_gqa", profile_id=profile["id"], hardware_profile_id=hardware["id"],
                  input_dtype="bf16", kv_dtype=FORMAT, fmha_q_dtype=FORMAT, tensor_dtype=FORMAT, output_dtype="bf16",
                  page_size=bf16.PAGE, page_placement=case.placement, cache_assumption=case.cache)
    if case.boundary == "kv_update":
        update = profile["update_us"][batch]
        return dict(common, latency_us=update, service_us={"kv_write": update},
                    traffic={"kv_write_bytes": case.batch * TOKEN_BYTES})
    work = traffic(case, hardware, profile["cache"])
    plan, active = bf16._plan(case, hardware, profile, path, work)
    memory_scale = profile["memory_service_scale"]
    resources = tuple(replace(resource, rate_per_us=resource.rate_per_us / memory_scale)
                      if resource.id in ("l2", "hbm") else resource for resource in plan.resources)
    plan = replace(plan, recipe="b200_worker_trtllm_gen_fp8_gqa", resources=resources)
    solved = solve(plan)
    service = {op.label: solved.intervals[op.id].end_us - solved.intervals[op.id].start_us for op in plan.ops}
    service["visible_split_merge"] = 0.
    return dict(common, latency_us=solved.makespan_us, service_us=service, traffic=work,
                logical_tensor_flops=4 * case.batch * bf16.Q_HEADS * case.length * bf16.DIM,
                issued_tensor_flops=4 * case.batch * bf16.KV_HEADS * bf16.Q_TILE * ceil(case.length / bf16.KV_TILE)
                * bf16.KV_TILE * bf16.DIM,
                kernel=path["kernel"], grid=path["grid"], block=path["block"], cluster_size=path["cluster_size"],
                modeled_active_ctas=active, merge="inside_main" if path["grid"][0] > 1 else "none",
                query_prepare_execution="fused_upstream", query_prepare_reference_us=profile["q_quant_us"][batch],
                dominant_service=max(service, key=service.get),
                **({"trace": [dict(stage=op.label, resource=op.demand.resource,
                                   start_us=solved.intervals[op.id].start_us, end_us=solved.intervals[op.id].end_us)
                              for op in plan.ops]} if trace else {}))
