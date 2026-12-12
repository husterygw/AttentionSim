"""FlashInfer MLA P32 FP8 storage with BF16 expansion, projection and FA4."""
from attention_sim.paths.mla import worker_expanded as expanded


def predict(spec, hw, *, trace=False):
    if spec.get("kv_dtype") not in ("fp8", "fp8_e4m3"):
        return dict(status="unsupported",reason="expected E4M3 KV")
    try:
        case = expanded.parse(dict(spec, kv_dtype="bf16"))
        p=expanded.load_worker_profile(hw)
        stages,chunks=expanded.recipe(case,hw,p["gemm_grid"])
    except (KeyError,TypeError,ValueError) as err:
        return dict(status="unsupported",reason=str(err))
    if case.boundary=="kv_update":
        return dict(status="unsupported", reason="FP8 writer has no validated worker timing")
    for stage in stages:
        if stage["kind"]=="gather":
            # Each row reads one E4M3 latent and writes one expanded BF16 latent.
            volume=stage["bytes"]*3//4
            stage.update(bytes=volume,features=(1.,min(36e6,volume)/1e6,max(0.,volume-36e6)/1e6))
    timeline,ops=expanded.execute(stages,p,trace=trace)
    times=dict(core=sum(r["duration_us"] for r in timeline if expanded.core_stage(r)),
               forward_mha=sum(r["duration_us"] for r in timeline))
    return dict(status="estimated",family="mla",phase=case.phase,execution="vllm_worker",
                route="flash_attn_mla_expanded",backend="FLASH_ATTN",boundary=case.boundary,
                latency_us=times[case.boundary],boundary_us=times,history_chunks=chunks,stages=timeline,
                page_size=expanded.PAGE,kv_dtype="fp8_e4m3",prefill_compute_dtype="bf16",
                history_kv_read_bytes=case.batch*case.past*expanded.LATENT_BYTES//2,
                profile_id=p["id"],hardware_profile_id=hw["id"],validation_scope="candidate",
                **({"trace":ops} if trace else {}))
