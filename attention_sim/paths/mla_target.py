"""Resource lower limits for the unbuilt DV-series projection/cache scenarios."""

from attention_sim.paths.mla_module import _profile


def bound(result, spec):
    if result["status"] != "scenario":
        return result
    target = _profile("dsa_portable.json")["targets"][result["target_spec"]]
    peak = target["dense_bf16_flops_s"] / 1e6
    dram = target["dram_bytes_s"] / 1e6
    b, h = len(spec["requests"]), spec["q_heads"]
    q, p = (spec["requests"][0][key] for key in ("query_tokens", "past_tokens"))
    m = b * q
    storage = spec.get("kv_dtype", "bf16")
    gemm = result["projection_dtype"]
    sizes = dict(
        input_proj=(2112, 7168),
        q_proj=(h * 192, 1536),
        output_proj=(7168, h * 128),
        current_kv_proj=(h * 256, 512),
    )
    intervals = result["stage_scenario_us"].copy()
    floors = {}
    for name, (n, k) in sizes.items():
        if name not in intervals:
            continue
        w = n * k * dict(bf16=2, fp8_block=1, nvfp4=0.5)[gemm]
        floors[name] = max(
            2 * m * n * k / (peak * dict(bf16=1, fp8_block=2, nvfp4=4)[gemm]),
            max(0, w - target["l2_bytes"]) / dram,
        )
    if "core" in intervals:
        decode = result["phase"] == "generation"
        if decode:
            pairs = b * h * (p + 1)
            flops = 2 * (576 + 512) * pairs
            # Absorbed Q and KV use the selected decode-cache precision.
            fp8 = storage == "fp8"
            cold = max(0, b * (p + 1) * 576 * (1 if fp8 else 2) - target["l2_bytes"])
        else:
            flops = 2 * (192 + 128) * b * h * q * (q + 1) // 2
            fp8 = spec.get("prefill_compute_dtype", "bf16") == "fp8"
            cold = 0
        floors["core"] = max(flops / (peak * (2 if fp8 else 1)), cold / dram)
    for name, floor in floors.items():
        intervals[name] = [max(floor, v) for v in intervals[name]]
    return dict(
        result,
        stage_scenario_us=intervals,
        scenario_us=[sum(v[i] for v in intervals.values()) for i in (0, 1)],
        resource_floor_us=floors,
        precision_peak_assumption="dense FP8 and NVFP4 peak at 2x and 4x BF16 respectively; verify against final target inventory",
    )
