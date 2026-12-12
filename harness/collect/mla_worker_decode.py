"""Independent vLLM worker decode primitives and controlled L2 residency."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
import vllm

from attention_sim.hardware.loader import read_profile
from benchmarks.flashinfer.mla_fp8 import paired, quantizer
from benchmarks.flashinfer.mla_gated import runtime
from harness.collect.graph_time import sample
from harness.collect.mla_module_local import layer
from harness.native import persist
from harness.suites.mla_worker_decode import PRIMITIVE_BATCHES as BATCHES
from harness.suites.mla_worker_decode import PRIMITIVE_LENGTHS as LENGTHS

HEADS = 128
CAPTURE = 8192


def kernel_timings(operation, prefix=None, *, launch_details=False, timeline=False):
    """Replay the same primitive as the worker and retain per-kernel activity."""
    operation()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        if prefix:
            prefix()
        operation()
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
    with TemporaryDirectory() as folder:
        trace = Path(folder) / "trace.json"
        prof.export_chrome_trace(str(trace))
        data = json.loads(trace.read_text())["traceEvents"]
    gpu = sorted(
        (x for x in data if x.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
        key=lambda x: x["ts"],
    )
    if not gpu or len(gpu) % 5:
        raise ValueError("incomplete primitive replay")
    stride = len(gpu) // 5
    per_kernel = []
    for i in range(stride):
        times = gpu[i::stride]
        if len({e["name"] for e in times}) != 1:
            raise ValueError("primitive replay sequence changed")
        item = {"kernel": times[0]["name"], "us": median(t["dur"] for t in times)}
        if launch_details:
            from harness.collect.worker_attention import launch_geometry

            item["launch"] = launch_geometry(times[0])
            item["samples_us"] = [t["dur"] for t in times]
        if timeline:
            item["starts_us"] = [t["ts"] - gpu[j * stride]["ts"] for j, t in enumerate(times)]
        per_kernel.append(item)
    return per_kernel


def core(out, index, shards, conditioned=False):
    quant = quantizer()
    for i, b in enumerate(BATCHES):
        if i % shards != index:
            continue
        for length in LENGTHS:
            if b * length > 8192:
                continue
            paths = paired(
                b, HEADS, length, quant, page_size=32, capture_max_length=CAPTURE
            )
            for cache, (methods, _) in zip(("bf16", "fp8"), paths, strict=True):
                path = out / f"{cache}-{b}-{length}.json"
                if path.exists():
                    continue
                op = methods["core"]
                if conditioned:
                    l2 = read_profile("dsa_portable.json")["targets"]["b200"][
                        "l2_bytes"
                    ]
                    sweep = torch.full(
                        (2 * l2 // 4,), 1, device="cuda", dtype=torch.float32
                    )

                    def evict(cache_buffer=sweep, write=methods["kv_update"]):
                        cache_buffer.add_(0.01)
                        write()

                    kernels = kernel_timings(methods["q_core"], evict)[2:]
                else:
                    kernels = kernel_timings(op)
                main = [k for k in kernels if "fmhasm" in k["kernel"].lower()]
                reductions = [
                    k for k in kernels if "fmhareduction" in k["kernel"].lower()
                ]
                if len(main) != 1 or "PagedKvDenseP32" not in main[0]["kernel"]:
                    raise ValueError(f"unexpected MLA kernel {kernels}")
                persist(
                    path,
                    {
                        "cache": cache,
                        "b": b,
                        "length": length,
                        "page_size": 32,
                        "capture_max_length": CAPTURE,
                        "main": main[0],
                        "reductions": reductions,
                        "other": [
                            k for k in kernels if k not in main and k not in reductions
                        ],
                        "event_us": sample(op),
                    },
                )


def projection_ops(mod, x, gemm):
    if gemm == "fp8_block":
        kernel = mod.quant_method.fp8_linear
        params = kernel._get_layer_params(mod)
        quant = partial(kernel.quant_fp8, x)
        data, scales = quant()
        matmul = partial(
            kernel.apply_block_scaled_mm,
            data,
            params.weight,
            scales,
            params.block_scale,
        )
    else:
        from vllm._custom_ops import scaled_fp4_quant
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
        )

        kernel = mod.quant_method.kernel
        if type(kernel).__name__ != "FlashInferCuteDslNvFp4LinearKernel":
            raise ValueError("expected the verified FlashInfer CuTe-DSL NVFP4 path")
        quant = partial(
            scaled_fp4_quant,
            x,
            mod.input_global_scale_inv,
            is_sf_swizzled_layout=True,
            backend="flashinfer-cutedsl",
        )
        data, scales = quant()
        packed = QuantizedActivation(
            data, scales, x.dtype, x.shape, kernel.input_quant_key()
        )
        matmul = partial(kernel.apply_weights, mod, packed)
    torch.testing.assert_close(matmul(), mod(x)[0], rtol=0, atol=0)
    return quant, matmul, type(kernel).__name__


def projection(cfg, out, gemm):
    op = layer(cfg, {"h": HEADS, "cache": "bf16", "compute": "bf16"})
    core_layer = op.mla_attn.mla_attn
    l2 = read_profile("dsa_portable.json")["targets"]["b200"]["l2_bytes"]
    sweep = torch.full((2 * l2 // 4,), 1, device="cuda", dtype=torch.float32)
    for b in BATCHES:
        v_in = torch.full((b, HEADS, 512), 0.01, device="cuda", dtype=torch.bfloat16)
        x = torch.empty((b, HEADS * 128), device="cuda", dtype=torch.bfloat16)
        v_up = partial(core_layer._v_up_proj, v_in, x)
        v_up()
        quant, matmul, backend = projection_ops(op.o_proj, x, gemm)

        # This control displaces FP8/NVFP4 weights before replay. The only
        # timed kernels are projection kernels, not the cache touch.
        def displace():
            sweep.add_(0.01)

        conditioned_operation = partial(op.o_proj, x)
        warmed = kernel_timings(matmul)
        displaced = kernel_timings(matmul, displace)[1:]
        after_v_up = kernel_timings(quant, v_up)[1:]

        def displace_then_v_up(project_values=v_up):
            displace()
            project_values()

        worker_like = kernel_timings(conditioned_operation, displace_then_v_up)[2:]
        hidden = torch.full((b, 7168), 0.01, device="cuda", dtype=torch.bfloat16)
        query = torch.full((b, 1536), 0.01, device="cuda", dtype=torch.bfloat16)

        def sibling_weights(inputs=hidden, compressed_query=query, project_values=v_up):
            op.fused_qkv_a_proj(inputs)
            op.q_b_proj(compressed_query)
            project_values()

        layerlike = kernel_timings(conditioned_operation, sibling_weights)
        # The target projection is the last quantization and GEMM.
        layerlike = layerlike[-len(worker_like) :]
        persist(
            out / f"{gemm}-{b}.json",
            {
                "gemm": gemm,
                "backend": backend,
                "b": b,
                "input_stride": list(x.stride()),
                "projection_shape": [7168, HEADS * 128],
                "l2_bytes": l2,
                "touch_bytes": sweep.numel() * sweep.element_size(),
                "quant_event_us": sample(quant),
                "gemm_event_us": sample(matmul),
                "quant": after_v_up,
                "gemm_hot": warmed,
                "gemm_displaced": displaced,
                "projection_conditioned": worker_like,
                "projection_siblings": layerlike,
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--gemm", choices=("fp8_block", "nvfp4"))
    p.add_argument("--condition-core", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires B200 with vLLM 0.32.0")
    torch.manual_seed(149)
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

    quant = None
    if a.gemm == "fp8_block":
        quant = Fp8Config(weight_block_size=[128, 128])
    elif a.gemm == "nvfp4":
        quant = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
    with runtime(quant_config=quant) as cfg:
        cfg.kernel_config.ir_op_priority.set_default()
        if a.gemm:
            projection(cfg, a.out, a.gemm)
        else:
            core(a.out, a.shard, a.shards, a.condition_core)


if __name__ == "__main__":
    main()
