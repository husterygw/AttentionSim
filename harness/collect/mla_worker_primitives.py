"""Measure compiled glue and native paged decode independently of worker forwards."""

import argparse
from functools import partial
from pathlib import Path

import torch
import vllm
from vllm import ir

from benchmarks.flashinfer.mla_gated import runtime
from harness.collect.graph_time import sample
from harness.collect.mla_module_local import layer
from harness.native import persist

HEADS = 128
GLUE_TOKENS = (1, 3, 7, 13, 25, 47, 97, 211, 397, 991, 2027, 4109, 8159)
DECODE_BATCH = (1, 3, 7, 15, 31)
DECODE_LENGTH = (17, 31, 32, 33, 97, 255, 481, 1009, 2041, 4091, 8179)


def glue(cfg, out):
    primitive = layer(cfg, {"h": HEADS, "cache": "bf16", "compute": "bf16"})
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    weight_q = primitive.q_a_layernorm.weight
    weight_kv = primitive.kv_a_layernorm.weight

    def norm(x):
        return (
            ir.ops.rms_norm(x[:, :1536], weight_q, 1e-6),
            ir.ops.rms_norm(x[:, 1536:2048], weight_kv, 1e-6),
        )

    def rope(pos, q, k):
        # The worker traces the native YaRN math and fuses the adjacent write
        # into the interleaved Q tensor.
        q[..., 128:], k = primitive.rotary_emb.forward_native(pos, q[..., 128:], k)
        return q, k

    compiled = {
        k: torch.compile(fn, fullgraph=True)
        for k, fn in (("dual_norm", norm), ("rope", rope))
    }
    for m in GLUE_TOKENS:
        source = torch.full((m, HEADS, 128), 0.01, **opts)
        destination = torch.empty_like(source)
        persist(
            out / f"prefill_output_copy-{m}.json",
            {
                "kind": "prefill_output_copy",
                "tokens": m,
                "samples_us": sample(partial(destination.copy_, source)),
            },
        )

        x = torch.full((m, 2112), 0.01, **opts)
        q = torch.full((m, HEADS, 192), 0.01, **opts)
        k = x[:, 2048:].unsqueeze(1)
        pos = torch.arange(m, device="cuda")
        with ir.enable_torch_wrap(False):
            for name, args in (("dual_norm", (x,)), ("rope", (pos, q, k))):
                f = compiled[name]
                f(*args)
                persist(
                    out / f"{name}-{m}.json",
                    {
                        "kind": name,
                        "tokens": m,
                        "samples_us": sample(partial(f, *args)),
                    },
                )


def core(out, capture_max_length):
    from benchmarks.flashinfer.mla_fp8 import paired, quantizer

    quant = quantizer()
    for b in DECODE_BATCH:
        for k in DECODE_LENGTH:
            pair = paired(
                b, HEADS, k, quant, page_size=32, capture_max_length=capture_max_length
            )
            for cache, (methods, _) in zip(("bf16", "fp8"), pair, strict=True):
                persist(
                    out / f"decode-{b}-{k}-{cache}.json",
                    {
                        "kind": "decode",
                        "b": b,
                        "length": k,
                        "cache": cache,
                        "page_size": 32,
                        "capture_max_length": capture_max_length,
                        "stages": {
                            name: sample(methods[name])
                            for name in ("core", "kv_update", "q_prepare")
                        },
                    },
                )


def projections(cfg, out, gemm):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    op = layer(cfg, {"h": HEADS, "cache": "bf16", "compute": "bf16"})
    modules = {
        "input_proj": op.fused_qkv_a_proj,
        "q_proj": op.q_b_proj,
        "output_proj": op.o_proj,
        "current_kv_proj": op.kv_b_proj,
    }
    tokens = (1, 3, 7, 15, 31, 63, 127, 257, 511, 1027, 2053, 4093, 8191)
    for stage, mod in modules.items():
        k = mod.input_size_per_partition
        n = (
            mod.output_size_per_partition
            if hasattr(mod, "output_size_per_partition")
            else mod.output_size
        )
        for m in tokens:
            x = torch.full((m, k), 0.01, device="cuda", dtype=torch.bfloat16)

            run = partial(mod, x)

            if isinstance(cfg.quant_config, Fp8Config) and stage == "input_proj":
                kernel = mod.quant_method.fp8_linear
                qx, scales = kernel.quant_fp8(x)
                params = kernel._get_layer_params(mod)

                run = partial(
                    kernel.apply_block_scaled_mm,
                    qx,
                    params.weight,
                    scales,
                    params.block_scale,
                )

            run()
            persist(
                out / f"{gemm}-{stage}-{m}.json",
                {
                    "kind": "projection",
                    "gemm": gemm,
                    "stage": stage,
                    "m": m,
                    "n": n,
                    "k": k,
                    "samples_us": sample(run),
                },
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("glue", "decode", "projection"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--gemm", choices=("bf16", "fp8_block", "nvfp4"), default="bf16")
    ap.add_argument("--capture-max-length", type=int)
    args = ap.parse_args()
    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires B200 and local vLLM 0.32.0")
    torch.manual_seed(117)
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

    quant = None
    if args.gemm == "fp8_block":
        quant = Fp8Config(weight_block_size=[128, 128])
    elif args.gemm == "nvfp4":
        quant = ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
    with runtime(quant_config=quant) as cfg:
        cfg.kernel_config.ir_op_priority.set_default()
        with torch._dynamo.config.patch(
            recompile_limit=64, accumulated_recompile_limit=128
        ):
            if args.kind == "projection":
                projections(cfg, args.out, args.gemm)
            elif args.kind == "glue":
                glue(cfg, args.out)
            else:
                core(args.out, args.capture_max_length)


if __name__ == "__main__":
    main()
