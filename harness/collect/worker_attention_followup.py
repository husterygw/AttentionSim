"""Independent production attention operations with prepared inputs."""

import argparse
import json
import re
from contextlib import ExitStack
from math import ceil
from pathlib import Path

from harness.native import persist


FLASH_KDA = re.compile(r"_flash_kda_fwd_(?:prepare|recurrence)")
MLA_CORE = re.compile(
    r"FlashAttentionForwardSm100|merge_attn_states|accumulate_mla_context"
)
GATED_CORE = re.compile(r"monolithicmla_decode|fmhaSm|fmhaReduction")
DSA_MAIN = re.compile(
    r"sparse_attn_fwd_kernel|(?:StaticTokenSparse.*ForGen)|fmhaReduction"
)
DSA_INDEX = re.compile(
    r"sm100_(?:paged_)?mqa_logits<|topKPerRow|cooperative_topk|indexer_k_quant_cache",
    re.I,
)
MEGA_MAIN = re.compile(
    r"fused_norm_rope_attn_rope_cast_fwd|fused_norm_rope_attn_rope_cast_decode"
)
V4_MAIN = re.compile(r"sparse_attn_fwd_kernel|flash_fwd_splitkv_mla_fp8_sparse")


def displaced_cache():
    import torch

    from attention_sim.paths.sm100.worker_attention import B200_L2_BYTES

    sweep = torch.ones(2 * B200_L2_BYTES // 4, dtype=torch.float32, device="cuda")

    def displace():
        sweep.add_(0.01)

    return displace


def mla_history(cfg, case):
    from benchmarks.flashinfer.mla_chunk import Operator
    from harness.collect.mla_worker_decode import kernel_timings

    b, q, p = (case[k] for k in ("b", "q", "p"))
    op = Operator(
        cfg, (b, 128, p, q), page_size=32, workspace=case.get("workspace", 65536)
    )
    return kernel_timings(op.forward, launch_details=True)


def kda(case):
    from benchmarks.vllm.delta_prefill_module import Case
    from harness.collect.mla_worker_decode import kernel_timings

    inputs = Case("kda", case["b"], case["q"], case["heads"], 7168, case["p"])

    def core():
        return inputs.core(inputs.mixed, *inputs.parts[2:])

    return kernel_timings(core, launch_details=True)


def gated(cfg, layer, case):
    from benchmarks.flashinfer.mla_gated import Case
    from harness.collect.mla_worker_decode import kernel_timings

    inputs = Case(cfg, layer, case["b"], case["p"] + 1, page_size=32)
    with inputs.context():
        operations = inputs.stages()
        return kernel_timings(
            operations["core"], displaced_cache(), launch_details=True
        )


def sparse_main(cfg, case):
    import torch
    from types import SimpleNamespace
    from vllm.v1.attention.selector import get_attn_backend

    from harness.collect.mla_worker_decode import kernel_timings

    b, q, p, h = (case[k] for k in ("b", "q", "p", "heads"))
    cache_dtype = "fp8" if case["cache"] == "fp8" else "auto"
    dtype = torch.float8_e4m3fn if cache_dtype == "fp8" else torch.bfloat16
    if cache_dtype == "fp8" or h == 16:
        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
            FlashInferMLASparseTRTLLMBackend,
        )

        backend = FlashInferMLASparseTRTLLMBackend
    else:
        backend = get_attn_backend(
            576, torch.bfloat16, cache_dtype, use_mla=True, use_sparse=True, num_heads=h
        )
    cfg.model_config.hf_text_config.index_topk = 2048
    impl = backend.get_impl_cls()(
        h,
        576,
        192**-0.5,
        1,
        None,
        None,
        cache_dtype,
        None,
        "decoder",
        None,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        v_head_dim=128,
        kv_b_proj=None,
        topk_indices_buffer=torch.empty(b * q, 2048, device="cuda", dtype=torch.int32),
    )
    widths = (torch.arange(1, q + 1, device="cuda", dtype=torch.int32) + p).repeat(b)
    count = widths.clamp(max=2048)
    step = torch.arange(2048, device="cuda", dtype=torch.int32)
    pages = ceil((p + q) / 64)
    table = torch.randperm(b * pages, device="cuda", dtype=torch.int32).reshape(
        b, pages
    )
    # Rotated causal intervals give exact valid counts and touch non-contiguous pages.
    logical = (step[None, :] + widths[:, None] // 3) % widths[:, None]
    block = table.repeat_interleave(q, dim=0).gather(1, (logical // 64).long())
    slots = torch.where(step < count[:, None], block * 64 + logical % 64, -1)
    query = torch.randn(b * q, h, 576, device="cuda", dtype=torch.bfloat16).to(dtype)
    cache = torch.full((b * pages, 64, 576), 0.125, device="cuda", dtype=dtype)
    if backend.get_name() == "FLASHMLA_SPARSE":

        def operation():
            return impl._bf16_flash_mla_kernel(query, cache, slots, count, h)
    else:
        impl._prepare_mqa_kernel(
            SimpleNamespace(_q_scale_float=1.0, _k_scale_float=1.0), cache.device
        )

        def operation():
            return impl._run_mqa_kernel(query, cache, slots, count)

    prefix = displaced_cache() if case["phase"] == "decode" else None
    return kernel_timings(operation, prefix, launch_details=True)


def dsa_index(cfg, case):
    import torch
    from vllm import _custom_ops as ops
    from vllm.utils.deep_gemm import fp8_fp4_mqa_logits

    from benchmarks.vllm.dsa_indexer import Case
    from harness.collect.mla_worker_decode import kernel_timings

    b, q, p = (case[k] for k in ("b", "q", "p"))
    inputs = Case(cfg, b, p + q, 419)
    if case["phase"] == "decode":
        with inputs.context():
            return kernel_timings(inputs.run, displaced_cache(), launch_details=True)
    n = b * q
    k = p + q
    device = torch.device("cuda")
    query = torch.rand(n, 64, 128, dtype=torch.bfloat16, device=device).to(
        torch.float8_e4m3fn
    )
    gate = torch.full((n, 64), 1 / 64, device=device)
    starts = (torch.arange(b, dtype=torch.int32, device=device) * k).repeat_interleave(
        q
    )
    ends = starts + torch.arange(
        p + 1, p + q + 1, dtype=torch.int32, device=device
    ).repeat(b)
    cu = torch.arange(0, (b + 1) * k, k, dtype=torch.int32, device=device)
    out = torch.empty(n, 2048, dtype=torch.int32, device=device)
    keys = torch.empty(b * k, 128, dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty(b * k, 4, dtype=torch.uint8, device=device)

    def operation():
        ops.cp_gather_indexer_k_quant_cache(
            inputs.cache, keys, scales, inputs.table, cu
        )
        logits = fp8_fp4_mqa_logits(
            (query, None),
            (keys, scales.view(torch.float32).view(-1)),
            gate,
            starts,
            ends,
            clean_logits=False,
        )
        ops.top_k_per_row_prefill(
            logits, starts, ends, out, n, logits.stride(0), logits.stride(1), 2048
        )

    return kernel_timings(operation, launch_details=True)


def mega(case, *, resident=False):
    import torch
    from benchmarks.vllm.v41_decode import packed
    from vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn import (
        _HEAD_DIM_V,
        _ROPE_ARGS,
        _SF_ARGS,
        alloc_mega_attn_output,
    )

    from harness.collect.mla_worker_decode import kernel_timings

    b, q, p, ratio = (case[k] for k in ("b", "q", "p", "ratio"))
    device = torch.device("cuda")
    query = torch.randn(b * q, 64, 512, device=device, dtype=torch.bfloat16)
    pos = torch.arange(p, p + q, device=device, dtype=torch.int32).repeat(b)
    angles = torch.arange(p + q + 1, device=device, dtype=torch.float32)[:, None] * (
        1 / 160000 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64)
    )
    rope = torch.cat((angles.cos(), angles.sin()), dim=1)
    sink = torch.zeros(64, device=device)
    out = alloc_mega_attn_output(b * q, 8, device)
    ops = torch.ops._flashmla_C
    scale = 512**-0.5
    if q == 1:
        raw = min(p + 1, 128)
        kv, _, table = packed([raw] * b, 32, False)
        ids = torch.arange(128, device=device, dtype=torch.int32)
        idx = table[:, ids.clamp(max=raw - 1).long() // 32] * 32 + ids % 32
        idx[:, raw:] = -1
        lengths = torch.full((b,), raw, device=device, dtype=torch.int32)
        extra_cache = extra_idx = extra_lens = None
        if ratio:
            n, block = (p + 1) // ratio, 128 // ratio
            extra, _, tbl = packed([n] * b, block, True)
            tokens = torch.full((b, 512), 0, dtype=torch.int32, device=device)
            for i in range(b):
                indices = torch.randperm(n, device=device, dtype=torch.int32)[:512]
                tokens[i, : indices.numel()] = indices
            extra_idx = tbl.gather(1, tokens.long() // block) * block + tokens % block
            extra_idx[:, n:] = -1
            extra_cache = extra.unsqueeze(-2)
            extra_lens = torch.full((b,), min(n, 512), device=device, dtype=torch.int32)

        def operation():
            ops.fused_norm_rope_attn_rope_cast_decode(
                query,
                kv.unsqueeze(-2),
                idx,
                scale,
                _HEAD_DIM_V,
                sink,
                lengths,
                extra_cache,
                extra_idx,
                extra_lens,
                False,
                0.0,
                pos,
                *_ROPE_ARGS,
                rope,
                8,
                *_SF_ARGS,
                out.data,
                out.scale,
            )
    else:
        first = max(0, p - 127)
        visible = pos - first + 1
        n = (p + q) // ratio if ratio else 0
        width = n + p + q - first
        mem = torch.randn(b * width, 1, 512, device=device, dtype=torch.bfloat16)
        offset = (
            torch.arange(b, device=device, dtype=torch.int32).repeat_interleave(q)
            * width
        )
        r = torch.arange(128, device=device, dtype=torch.int32)
        valid = visible.clamp(max=128)
        window = torch.where(
            r < valid[:, None],
            offset[:, None] + n + visible[:, None] - valid[:, None] + r,
            -1,
        )
        if ratio:
            k = torch.arange(512, device=device, dtype=torch.int32)
            kvalid = ((pos + 1) // ratio).clamp(max=512)
            sparse = torch.where(k < kvalid[:, None], offset[:, None] + k, -1)
            column = torch.arange(640, device=device, dtype=torch.int32)
            # The kernel consumes a compact selection followed by padding.
            index = torch.where(
                column < kvalid[:, None],
                sparse[:, column.clamp(max=511)],
                window.gather(1, (column - kvalid[:, None]).clamp(0, 127).long()),
            )
            valid = valid + kvalid
            index = torch.where(column < valid[:, None], index, -1)
        else:
            index = window

        def operation():
            ops.fused_norm_rope_attn_rope_cast_fwd(
                query,
                mem,
                index.unsqueeze(1),
                scale,
                _HEAD_DIM_V,
                sink,
                valid,
                False,
                0.0,
                pos,
                *_ROPE_ARGS,
                rope,
                8,
                *_SF_ARGS,
                out.data,
                out.scale,
            )

    prefix = displaced_cache() if q == 1 and not resident else None
    return kernel_timings(operation, prefix, launch_details=True)


def v41_gather(case):
    import torch
    from benchmarks.vllm.v41_decode import packed
    from harness.collect.mla_worker_decode import kernel_timings
    from vllm.models.deepseek_v41.common.ops.cache_utils import dequantize_and_gather_k_cache

    b, q, p, ratio = (case[key] for key in ("b", "q", "p", "ratio"))
    if q == 1:
        raise ValueError("Mega decode consumes packed caches directly")
    window = q + min(p, 127)
    blocks = [("mxfp8", p + q, window, 32, 528)]
    if ratio:
        compressed = (p + q) // ratio
        blocks.append(("nvfp4", compressed, compressed, 128 // ratio, 288))
    runs = []
    for dtype, length, rows, block_size, row_bytes in blocks:
        if not rows:
            continue
        cache, reference, page_table = packed([length] * b, block_size, dtype == "nvfp4")
        seq_lens = torch.full((b,), length, dtype=torch.int32, device="cuda")
        gather_lens = torch.full_like(seq_lens, rows) if dtype == "mxfp8" else None
        output = torch.empty((b, rows, 512), dtype=torch.bfloat16, device="cuda")

        def operation():
            dequantize_and_gather_k_cache(
                output, cache, seq_lens, gather_lens, page_table, block_size, 0
            )

        operation()
        logical = torch.arange(length - rows, length, device="cuda")
        physical = page_table[:, logical // block_size] * block_size + logical % block_size
        torch.testing.assert_close(output, reference[physical], rtol=0, atol=0)
        runs.append({
            "format": dtype,
            "rows": b * rows,
            "packed_input_bytes": b * rows * row_bytes,
            "workspace_output_bytes": b * rows * 1024,
            "stages": kernel_timings(operation, launch_details=True),
        })
    return runs


def native_v4(case):
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        is_workspace_manager_initialized,
    )
    import torch

    from harness.collect.mla_worker_decode import kernel_timings

    b, q, p, ratio = (case[k] for k in ("b", "q", "p", "ratio"))
    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda"))
    if case["phase"] != "decode":
        from benchmarks.vllm.v4_prefill import Case

        inputs = Case({0: "swa", 4: "csa", 128: "hca"}[ratio], [(p, q)] * b)
    elif ratio == 4:
        from benchmarks.vllm.v4_csa import Case

        inputs = Case([p] * b, 512)
    else:
        from benchmarks.vllm.v4_decode import Case

        count = (p + 1) // ratio if ratio else None
        inputs = Case(
            [min(p + 1, 128)] * b,
            [count] * b if ratio else None,
            [max(0, p + 1 - 128) % 64] * b,
            past=[p] * b,
        )
    return kernel_timings(
        inputs.run, displaced_cache() if q == 1 else None, launch_details=True
    )


def main():
    import torch
    import vllm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("cohort")
    parser.add_argument("output", type=Path)
    v41 = parser.add_mutually_exclusive_group()
    v41.add_argument("--v41-gather", action="store_true")
    v41.add_argument("--v41-resident", action="store_true")
    args = parser.parse_args()
    if vllm.__version__ != "0.32.0" or torch.cuda.get_device_name() != "NVIDIA B200":
        parser.error("requires local vLLM 0.32.0 and B200")
    selected = set(args.cohort.split(","))
    rows = [
        c for c in json.loads(args.panel.read_text())["rows"] if c["cohort"] in selected
    ]
    kinds = {c["kind"] for c in rows}
    if len(kinds) != 1:
        parser.error("select cohorts for one family")
    kind = rows[0]["kind"]
    if (args.v41_gather or args.v41_resident) and kind != "v41":
        parser.error("V4.1 probe requires a V4.1 cohort")
    with ExitStack() as stack, torch.inference_mode():
        cfg = layer = None
        if kind == "mla":
            from benchmarks.flashinfer.mla_prefill import environment

            cfg = stack.enter_context(environment())
            cfg.cache_config.block_size = 32
        elif kind == "gated":
            from benchmarks.flashinfer.mla_gated import runtime, layer as make_layer

            cfg = stack.enter_context(runtime())
            cfg.cache_config.block_size = 32
            layer = make_layer(cfg, rows[0]["heads"])
        elif kind == "dsa":
            from benchmarks.flashinfer.mla_gated import runtime

            cfg = stack.enter_context(runtime())
        for case in rows:
            output = args.output / f"{case['id']}.json"
            if output.exists():
                continue
            try:
                if kind == "mla":
                    stages = mla_history(cfg, case)
                elif kind == "kda":
                    stages = kda(case)
                elif kind == "gated":
                    stages = gated(cfg, layer, case)
                elif kind == "dsa":
                    stages = sparse_main(cfg, case) + dsa_index(cfg, case)
                elif kind == "v41":
                    stages = (
                        v41_gather(case) if args.v41_gather
                        else mega(case, resident=args.v41_resident)
                    )
                elif kind == "v4":
                    stages = native_v4(case)
                else:
                    raise ValueError(f"no prepared operation for {kind}")
                record = {"case": case, "vllm": vllm.__version__, "stages": stages}
            except (RuntimeError, ValueError) as e:
                record = {"case": case, "error": str(e)}
            persist(output, record)
            print("PRIMITIVE", case["id"], record.get("error", "ok"), flush=True)


if __name__ == "__main__":
    main()
