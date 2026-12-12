"""Resident-weight graph correction from isolated vLLM 0.24 quantized projections."""

from attention_sim.paths.mla import module as mla_module


def correct(result, b, h, q, gemm, sku):
    if result["status"] != "estimated" or gemm == "bf16":
        return result
    target = mla_module._profile("dsa_portable.json")["targets"][sku]
    source = mla_module._profile("dsa_portable.json")["targets"]["b200"]
    profile = mla_module._profile("mla_resident.json")
    services = result["service_us"].copy()
    dims = {
        "input_proj": (2112, 7168),
        "q_proj": (h * 192, 1536),
        "output_proj": (7168, h * 128),
        "current_kv_proj": (h * 256, 512),
    }
    paths = [key for key in dims if key in services]
    m = b * q
    packed = (1 + 4 / 128**2) if gemm == "fp8_block" else (0.5 + 1 / 16)
    footprint = sum(dims[k][0] * dims[k][1] * packed for k in paths) + 2 * m * (
        7168 + h * (192 + 128)
    )
    if result["phase"] == "generation":
        footprint += h * 256 * 512 * 2
    residency = min(1.0, target["l2_bytes"] / footprint)
    for stage in paths:
        n, k = dims[stage]
        # Limit savings at the native compute floor; both GEMM profiles quote dense BF16 peak.
        precision_ratio = 2 if gemm == "fp8_block" else 4
        floor = 2 * m * n * k / (target["dense_bf16_flops_s"] * precision_ratio / 1e6)
        saving = (
            profile["resident_saving_us"][gemm]
            * residency
            * source["dram_bytes_s"]
            / target["dram_bytes_s"]
        )
        services[stage] -= min(max(0, services[stage] - floor), saving)
    return dict(
        result,
        projection_protocol="resident",
        latency_us=sum(services.values()),
        service_us=services,
        projection_profile_id=profile["id"],
    )


def predict(spec, *, local=False):
    r = mla_module.predict(spec, local=local)
    if r["status"] == "scenario":
        return dict(r, projection_protocol="base_scenario")
    if r["status"] != "estimated":
        return r
    return correct(
        r,
        len(spec["requests"]),
        spec["q_heads"],
        spec["requests"][0]["query_tokens"],
        r["projection_dtype"],
        r["target_spec"],
    )
