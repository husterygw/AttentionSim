"""Kernel services for the compiled H=128, page-32 worker decode path."""

from math import ceil

PROFILE = "mla_worker_decode.json"
HEADS = 128
PAGE = 32


def has_external_reduction(batch):
    # The captured Q16 family reduces internally at one and two requests.
    # The measured Q64/GmemSep family publishes partials above that point.
    return batch >= 3


def main_features(batch, length, cache):
    width = 1 if cache == "fp8" else 2
    page_mb = batch * ceil(length / PAGE) * (PAGE * 576 * width + 4) / 1e6
    if has_external_reduction(batch):
        return (1.0, page_mb)
    return (1.0, batch - 1.0, page_mb)


def reduction_features(batch, length):
    # The separate Q64 family uses 128-token KV tiles. Each partial carries
    # 512 BF16 values plus FP32 max/sum, with one final BF16 write.
    scale_bytes = 2 * 4
    partials = ceil(length / 128)
    byte_count = batch * HEADS * (partials * (2 * 512 + scale_bytes) + 2 * 512)
    return (1.0, byte_count / 1e6)


def quant_features(batch, dtype):
    k = HEADS * 128
    output_bytes = k + ceil(k / 128) if dtype == "fp8_block" else k / 2 + ceil(k / 16)
    return 1.0, batch * (2 * k + output_bytes) / 1e6


def output_features(batch):
    return 1.0, 2 * batch * 7168 * HEADS * 128 / 1e12


def output_stages(profile, dtype, batch, source, target, projection_launch):
    quant = profile["output"][dtype]
    quant_start, quant_rate = quant["quant"]
    _, traffic = quant_features(batch, dtype)
    scalar = max(source[k] / target[k] for k in ("scalar_flops_s", "dram_bytes_s"))
    yield "output_quant", quant_start, quant_rate * traffic, scalar
    gemm_start, gemm_rate = quant["gemm"]
    _, flops = output_features(batch)
    # Isolate the existing projection launch estimate from the standing
    # weight service. Reuse the independently measured cold bound if the
    # target cannot hold the sibling projection set in L2.
    launch = min(projection_launch, gemm_start)
    memory = gemm_start - launch
    if target["l2_bytes"] < min(source["l2_bytes"], quant["working_set_bytes"]):
        memory += quant["extra_cold_us"]
    bandwidth = source["dram_bytes_s"] / target["dram_bytes_s"]
    yield "output_proj", launch, memory, bandwidth
    yield (
        "output_proj",
        0,
        gemm_rate * flops,
        source["dense_bf16_flops_s"] / target["dense_bf16_flops_s"],
    )
