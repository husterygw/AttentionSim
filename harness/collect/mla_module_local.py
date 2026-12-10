"""Measure frozen full DeepSeek-V3 layers using the installed B200 vLLM runtime."""

import argparse
from math import ceil
from pathlib import Path

import torch
import vllm
from vllm.config import CUDAGraphMode
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.attention.mla_attention import (
    backend_supports_prefill_query_quantization,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLAAttention
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum

from benchmarks.flashinfer.mla_gated import runtime
from harness.collect.graph_time import sample
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.mla_release import LOCK


def layer(cfg, c):
    cfg.compilation_config.static_forward_context.clear()
    h = c["h"]
    hf = cfg.model_config.hf_text_config
    hf.num_attention_heads = hf.num_key_value_heads = h
    hf.q_lora_rank, hf.rms_norm_eps = 1536, 1e-6
    hf.rope_parameters = {
        "rope_type": "yarn",
        "rope_theta": 10000,
        "factor": 40.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 4096,
    }
    cfg.cache_config.cache_dtype = "fp8_e4m3" if c["cache"] == "fp8" else "auto"
    fp8 = c["compute"] == "fp8"
    cfg.attention_config.use_prefill_query_quantization = fp8
    cfg.attention_config.mla_prefill_backend = (
        MLAPrefillBackendEnum.TRTLLM_RAGGED if fp8 else None
    )
    backend_supports_prefill_query_quantization.cache_clear()
    quant = cfg.quant_config
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        op = DeepseekV2MLAAttention(
            cfg,
            hf,
            7168,
            h,
            128,
            64,
            128,
            1536,
            512,
            max_position_embeddings=32768,
            cache_config=cfg.cache_config,
            quant_config=quant,
            prefix="model.layers.0.self_attn",
        )
        for name, p in op.named_parameters():
            if p.dtype in (torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2):
                p.zero_()
            else:
                p.fill_(1.0 if "scale" in name or p.ndim == 1 else 0.001)
            if not p.is_cuda:
                raise ValueError(f"unmaterialized synthetic weight {name}")
    process_weights_after_loading(op, cfg.model_config, torch.device("cuda:0"))
    return op.eval()


def observe(cfg, op, c, timeline=False, primitives=False):
    b, q, p = c["b"], c["q"], c["p"]
    k = p + q
    core = op.mla_attn.mla_attn
    spec = core.get_kv_cache_spec(cfg)
    pages = ceil(k / 64)
    table = torch.arange(b * pages, device="cuda", dtype=torch.int32).reshape(b, pages)
    pos = torch.arange(p, k, device="cuda").repeat(b)
    cols = torch.arange(p, k, device="cuda")
    slots = (table[:, cols // 64].long() * 64 + cols % 64).flatten()
    if pages % 2:
        table = torch.nn.functional.pad(table, (0, 1))
    starts = torch.arange(b + 1, dtype=torch.int32) * q
    lengths = torch.full((b,), k, dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=starts.cuda(),
        query_start_loc_cpu=starts,
        seq_lens=lengths.cuda(),
        seq_lens_cpu_upper_bound=lengths,
        num_reqs=b,
        num_actual_tokens=b * q,
        max_query_len=q,
        max_seq_len=k,
        block_table_tensor=table,
        slot_mapping=slots,
        is_prefilling=torch.full((b,), q > 1, dtype=torch.bool),
    )
    builder = core.attn_backend.get_builder_cls()(
        spec, [core.layer_name], cfg, torch.device("cuda:0")
    )
    meta = builder.build(0, common)
    if (meta.num_prefills, meta.num_decodes) != ((b, 0) if q > 1 else (0, b)):
        raise ValueError("wrong phase")
    if q > 1 and meta.prefill.q_data_type != (
        torch.float8_e4m3fn if c["compute"] == "fp8" else torch.bfloat16
    ):
        raise ValueError("wrong prefill compute dtype")
    cache = torch.zeros((b * pages, 1, 64, 576), device="cuda", dtype=spec.dtype)
    core.bind_kv_cache(cache)
    x = torch.full((b * q, 7168), 0.01, device="cuda", dtype=torch.bfloat16)
    with set_forward_context(
        {core.layer_name: meta},
        cfg,
        num_tokens=b * q,
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        slot_mapping={core.layer_name: slots},
    ):

        def fn():
            return op(pos, x, None)

        out = fn()
        if out.shape != x.shape or not torch.isfinite(out).all().item():
            raise ValueError("invalid native module output")
        if primitives:
            from harness.collect.mla_timeline import measure_primitives

            return dict(graph=True, **measure_primitives(fn, op))
        samples = sample(fn)
        diagnostics = {}
        if timeline:
            from harness.collect.mla_timeline import diagnose

            diagnostics = diagnose(fn, op, meta)
    return {
        **diagnostics,
        "samples_us": samples,
        "graph": True,
        "backend": core.attn_backend.get_name()
        if q == 1
        else meta.prefill.prefill_backend.get_name(),
        "cache_dtype": core.kv_cache_dtype,
        "fused_qkv_rmsnorm": op.mla_attn.fuse_qkv_rmsnorm,
        "projection": type(op.o_proj.quant_method).__name__,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--indices", type=int, nargs="+")
    ap.add_argument("--lock", type=Path, default=LOCK)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--timeline", action="store_true")
    mode.add_argument("--primitives", action="store_true")
    a = ap.parse_args()
    if not 0 <= a.shard < a.count:
        ap.error("--shard must be in [0, --count)")
    lock = verified(a.lock)
    if vllm.__version__.split("+")[0] != "0.32.0":
        raise ValueError("local validation requires vLLM 0.32.0")
    for gemm, quant in (
        ("bf16", None),
        ("fp8_block", Fp8Config(weight_block_size=[128, 128])),
        ("nvfp4", ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)),
    ):
        indices = [
            i
            for i, c in enumerate(lock["rows"])
            if c["gemm"] == gemm
            and i % a.count == a.shard
            and (a.indices is None or i in a.indices)
            and not (a.out / f"{i}.json").exists()
        ]
        if not indices:
            continue
        with runtime(quant_config=quant) as cfg:
            cfg.scheduler_config.max_num_seqs = 32
            cfg.scheduler_config.max_num_batched_tokens = 16384
            cfg.kernel_config.ir_op_priority.set_default()
            for i in indices:
                c = lock["rows"][i]
                path = a.out / f"{i}.json"
                if path.exists():
                    continue
                op = layer(cfg, c)
                result = observe(cfg, op, c, a.timeline, a.primitives)
                persist(
                    path,
                    dict(
                        case=c,
                        suite_id=lock["id"],
                        vllm=vllm.__version__,
                        torch=torch.__version__,
                        cuda=torch.version.cuda,
                        device=torch.cuda.get_device_name(),
                        uuid=str(torch.cuda.get_device_properties(0).uuid),
                        custom_ops=list(cfg.compilation_config.custom_ops),
                        rms_norm_priority=cfg.kernel_config.ir_op_priority.rms_norm,
                        **result,
                    ),
                )
                del op
                print(i, c, flush=True)


if __name__ == "__main__":
    main()
