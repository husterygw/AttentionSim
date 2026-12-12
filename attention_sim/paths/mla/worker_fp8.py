"""Resource route for native E4M3 absorbed MLA on B200."""

from dataclasses import asdict, replace

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import PhysicalOp, ResourceDemand
from attention_sim.paths.mla import worker_bf16 as bf16
from attention_sim.solvers.resource import solve

PROFILE = "worker_mla_decode_fp8.json"
FORMAT = "fp8_e4m3"
TOKEN_BYTES = bf16.QK
PAGE_BYTES = bf16.PAGE * TOKEN_BYTES
BATCHES = bf16.BATCHES


def spec_shape(spec):
    if spec.get("kv_dtype") != FORMAT:
        raise ValueError("expected E4M3 latent storage for this route")
    boundary = spec.get("boundary", "core")
    normalized = dict(spec, kv_dtype="bf16", boundary="core" if boundary == "q_core" else boundary)
    return replace(bf16.spec_shape(normalized), boundary=boundary)


def load_worker_profile(hardware, path=None):
    p = read_profile(PROFILE, path)
    if (p.get("kind"), p.get("base_id")) != ("b200_worker_mla_fp8_p32", hardware["id"]):
        raise ValueError("incompatible B200 E4M3 MLA worker profile")
    return p


def work(batch, length, card, sm):
    qty = bf16.work(batch, length, card, sm)
    for key in ("unique_kv_bytes", "kv_requested_bytes", "l2_operands_bytes"):
        qty[key] //= 2
    return qty


def memory_terms(qty, first, card, hardware, measured, cache):
    active = qty["active_ctas"]
    l2 = stream_rate(hardware, "l2", PAGE_BYTES, active)
    first_l2 = stream_rate(hardware, "l2", PAGE_BYTES, first["active_ctas"])
    hbm = stream_rate(hardware, "hbm", PAGE_BYTES, active)
    retained = 0
    if cache == "warm":
        retained = qty["unique_kv_bytes"]
    elif cache == "after_kv_write":
        retained = qty["grid"][2] * TOKEN_BYTES
    read_ratio = measured["l2_read_per_operand"]
    write_ratio = measured.get("main_partial_write_ratio", 0.)
    l2_bytes = qty["l2_operands_bytes"] * read_ratio + qty["partial_read_bytes"] * write_ratio
    first_bytes = first["l2_operands_bytes"] * read_ratio + first["partial_read_bytes"] * write_ratio
    return dict(l2_rate=l2, hbm_rate=hbm, l2_bytes=l2_bytes, hbm_bytes=qty["unique_kv_bytes"] - retained,
                resident_bytes=retained, steady_l2_bytes=max(0., l2_bytes - first_bytes * l2 / first_l2))


def build_plan(case, qty, card, hardware, profile):
    first = work(case.batch, 1, card, hardware["inventory"]["sm_count"])
    measured = profile["main"][card["mode"]]
    memory = memory_terms(qty, first, card, hardware, measured, case.cache)
    base, _ = bf16.build_plan(case, qty, card, hardware, profile)
    rates = {"l2": memory["l2_rate"], "hbm": memory["hbm_rate"]}
    bytes_by_op = {"l2": memory["steady_l2_bytes"] * measured["exposed_l2_fraction"], "hbm": memory["hbm_bytes"]}
    resources = tuple(replace(r, rate_per_us=rates[r.id]) if r.id in rates else r for r in base.resources)
    ops = [replace(op, demand=replace(op.demand, quantity=bytes_by_op[op.id])) if op.id in bytes_by_op else op for op in base.ops]
    if case.boundary == "q_core":
        ops[0] = replace(ops[0], deps=("q_prepare",))
        ops.insert(0, PhysicalOp("q_prepare", "query_concat_and_quantize", "core",
                                 ResourceDemand("shell", profile["query_us"][str(case.batch)], "us")))
    return replace(base, recipe="worker_mla_absorbed_fp8_p32", resources=resources, ops=tuple(ops)), memory


def predict(spec, hardware, profile, *, trace=False):
    try:
        case = spec_shape(spec)
    except (KeyError, TypeError, ValueError) as error:
        return dict(status="unsupported", reason=str(error))
    batch = str(case.batch)
    card = profile["dispatch"].get(batch)
    if card is None:
        return dict(status="unsupported", reason="batch has no verified E4M3 MLA launch")
    if case.boundary in ("core", "q_core") and case.boundary not in profile.get("verified_boundaries", ("core", "q_core")):
        return dict(status="unsupported", reason="this native E4M3 MLA boundary did not pass its holdout")
    common = dict(status="estimated", execution="vllm_worker", family="mla", backend="FLASHINFER_MLA",
                  recipe="trtllm_gen_mla_absorbed_fp8", boundary=case.boundary, profile_id=profile["id"],
                  hardware_profile_id=hardware["id"], cache_assumption=case.cache, page_placement=case.placement,
                  page_size=bf16.PAGE, input_dtype="bf16", kv_dtype=FORMAT, fmha_q_dtype=FORMAT,
                  tensor_dtype=FORMAT, partial_o_dtype="bf16", output_dtype="bf16")
    if case.boundary == "kv_update":
        duration = profile["update_us"][batch]
        scope = "native_worker_writer" if profile.get("writer_pass") else "detached_writer_diagnostic"
        return dict(common, latency_us=duration, service_us={"kv_write": duration}, validation_scope=scope,
                    traffic={"kv_write_bytes": case.batch * TOKEN_BYTES})
    qty = work(case.batch, case.length, card, hardware["inventory"]["sm_count"])
    plan, memory = build_plan(case, qty, card, hardware, profile)
    execution = solve(plan)
    intervals = execution.intervals
    query = profile["query_us"][batch]
    main = max(intervals[k].end_us for k in ("l2", "hbm", "tensor")) - intervals["shell"].start_us
    reducer = intervals.get("merge")
    reduce = reducer.end_us - reducer.start_us if reducer else 0.
    traffic = {k: v for k, v in qty.items() if k.endswith("_bytes")}
    traffic.update(estimated_l2_service_bytes=memory["l2_bytes"], estimated_hbm_kv_read_bytes=memory["hbm_bytes"],
                   assumed_l2_resident_bytes=memory["resident_bytes"], query_prepare_output_bytes=case.batch * bf16.HEADS * bf16.QK)
    if reducer:
        traffic["estimated_merge_l2_bytes"] = (qty["partial_read_bytes"] + qty["output_write_bytes"]) * profile["merge"]["l2_ratio"]
    service = {x.label: intervals[x.id].end_us - intervals[x.id].start_us for x in plan.ops}
    scope = "native_worker_core" if case.cache == "after_kv_write" else "isolated_cache_control"
    return dict(common, latency_us=execution.makespan_us, main_us=main, merge_us=reduce, query_prepare_us=query,
                core_us=main + reduce, q_core_us=query + main + reduce, service_us=service, traffic=traffic,
                qk_dim=bf16.QK, latent_output_dim=bf16.VALUE, launch=card, validation_scope=scope,
                geometry={k: v for k, v in qty.items() if k not in traffic},
                merge="separate" if reducer else "inside_main",
                **({"trace": [dict(stage=op.label, resource=op.demand.resource, **asdict(intervals[op.id]))
                              for op in plan.ops]} if trace else {}))
