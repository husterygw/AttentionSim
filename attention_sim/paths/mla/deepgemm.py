"""Minimum native W8A8 block GEMM service for the vLLM 0.24 decode graph."""

from attention_sim.paths.mla import module as mla_module, resident as mla_resident


def features(m, n, k):
    # One block scale per 128x128 weight, one scale per 128 input elements.
    mb = (n * k * (1 + 4 / 128**2) + m * k * (3 + 4 / 128) + 2 * m * n) / 1e6
    return (1.0, k / 1024, mb, 2 * m * n * k / 1e9)


def correct(r, b, h, q, sku):
    if (
        r["status"] != "estimated"
        or r["projection_dtype"] != "fp8_block"
        or r["phase"] != "generation"
    ):
        return r
    p = mla_module._profile("mla_deepgemm.json")
    base = mla_module._profile("dsa_portable.json")["targets"]
    services = r["service_us"].copy()
    for key, n, k in (
        ("input_proj", 2112, 7168),
        ("q_proj", 192 * h, 1536),
        ("output_proj", 7168, 128 * h),
    ):
        _, ksteps, mb, gflops = features(b * q, n, k)
        start, step, mem, tensor = p["coefficients"]
        floor = (
            start
            + step * ksteps
            + max(
                mem * mb * base["b200"]["dram_bytes_s"] / base[sku]["dram_bytes_s"],
                tensor
                * gflops
                * base["b200"]["dense_bf16_flops_s"]
                / base[sku]["dense_bf16_flops_s"],
            )
        )
        services[key] = max(services[key], floor)
    return dict(
        r,
        projection_protocol="native",
        service_us=services,
        latency_us=sum(services.values()),
        decode_gemm_profile_id=p["id"],
    )


def predict(spec, *, local=False):
    r = mla_resident.predict(spec, local=local)
    if r["status"] != "estimated":
        return r
    return correct(
        r,
        len(spec["requests"]),
        spec["q_heads"],
        spec["requests"][0]["query_tokens"],
        r["target_spec"],
    )
