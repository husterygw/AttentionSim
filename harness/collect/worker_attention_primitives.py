"""Measure prepared native kernels independently of the vLLM worker."""

import argparse
import json
from pathlib import Path

from harness.collect.worker_attention import DENSE_CORE, GDN_CORE, KDA_DECODE
from harness.native import persist


def dense(case, cache_state, *, launch_details=False):
    import torch
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    from flashinfer.prefill import trtllm_batch_context_with_kv_cache

    from harness.collect.mla_worker_decode import kernel_timings

    b, q, p = (case[k] for k in ("b", "q", "p"))
    g, k, page = case["kv_heads"], p + q, 16
    pages = (k + page - 1) // page
    dtype = torch.float8_e4m3fn if case["cache"] == "fp8" else torch.bfloat16
    query = torch.randn((b * q, 32, 128), dtype=torch.bfloat16, device="cuda").to(dtype)
    kv = torch.full((b * pages, 2, g, page, 128), 0.125, dtype=dtype, device="cuda")
    table = torch.randperm(b * pages, dtype=torch.int32, device="cuda").view(b, pages)
    lengths = torch.full((b,), k, dtype=torch.int32, device="cuda")
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
    out = torch.empty_like(query, dtype=torch.bfloat16)
    arguments = dict(
        query=query,
        kv_cache=kv.unbind(1),
        workspace_buffer=workspace,
        block_tables=table,
        seq_lens=lengths,
        bmm1_scale=128**-0.5,
        bmm2_scale=1.0,
        out=out,
    )
    if case["phase"] == "decode":
        offsets = torch.arange(b + 1, device="cuda", dtype=torch.int32)

        def operation():
            return trtllm_batch_decode_with_kv_cache(
                **arguments,
                max_seq_len=8192,
                backend="trtllm-gen",
                kv_layout="HND",
                max_q_len=1,
                cum_seq_lens_q=offsets,
            )
    else:
        offsets = torch.arange(b + 1, device="cuda", dtype=torch.int32)
        qo, ko = offsets * q, offsets * pages

        def operation():
            return trtllm_batch_context_with_kv_cache(
                **arguments,
                max_q_len=q,
                max_kv_len=k,
                batch_size=b,
                cum_seq_lens_q=qo,
                cum_seq_lens_kv=ko,
            )

    prefix = None
    if cache_state in ("cold", "after_kv_write"):
        from attention_sim.paths.sm100.worker_attention import B200_L2_BYTES

        sweep = torch.ones(2 * B200_L2_BYTES // 4, dtype=torch.float32, device="cuda")

        if cache_state == "after_kv_write":
            from vllm import _custom_ops as ops

            positions = lengths - 1
            slots = (table[torch.arange(b, device="cuda"), positions // page].long()
                     * page + positions % page)
            keys = torch.full((b, g, 128), 0.125, dtype=torch.bfloat16, device="cuda")
            values = torch.full_like(keys, 0.25)
            scales = torch.ones((), device="cuda")
            key_cache, value_cache = (x.transpose(1, 2) for x in arguments["kv_cache"])
            cache_dtype = "fp8" if case["cache"] == "fp8" else "auto"

            def prefix():
                sweep.add_(0.01)
                ops.reshape_and_cache_flash(keys, values, key_cache, value_cache, slots,
                                            cache_dtype, scales, scales)
        else:
            def prefix():
                sweep.add_(0.01)

    return select(kernel_timings(operation, prefix, launch_details=launch_details), DENSE_CORE)


def gdn(case):
    import torch
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        fi_chunk_gated_delta_rule,
    )

    from harness.collect.mla_worker_decode import kernel_timings

    b, q = case["b"], case["q"]
    options = dict(device="cuda", dtype=torch.bfloat16)
    query = torch.randn(1, b * q, 16, 128, **options)
    key = torch.randn_like(query)
    value = torch.randn(1, b * q, 32, 128, **options)
    gate = -torch.rand(1, b * q, 32, device="cuda")
    beta = torch.rand_like(gate)
    state = torch.zeros(b, 32, 128, 128, device="cuda")
    offsets = torch.arange(0, (b + 1) * q, q, device="cuda", dtype=torch.long)

    def operation():
        return fi_chunk_gated_delta_rule(
            query, key, value, gate, beta, state, True, offsets
        )

    return select(kernel_timings(operation), GDN_CORE)


def select(timings, pattern):
    stages = [item for item in timings if pattern.search(item["kernel"])]
    if not stages:
        raise ValueError(
            f"unmatched primitive kernels: {[v['kernel'][:120] for v in timings]}"
        )
    return stages


def kda(case):
    from benchmarks.vllm.kda_fused import Case
    from harness.collect.mla_worker_decode import kernel_timings

    inputs = Case(case["b"], case["heads"])

    def operation():
        return inputs.core(inputs.project())

    return select(kernel_timings(operation), KDA_DECODE)


def main():
    import torch
    import vllm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("cohort")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cache-state", choices=("resident", "cold", "after_kv_write"), default="resident"
    )
    parser.add_argument("--launch-details", action="store_true")
    args = parser.parse_args()
    if vllm.__version__ != "0.32.0" or torch.cuda.get_device_name() != "NVIDIA B200":
        parser.error("requires local vLLM 0.32.0 and B200")
    groups = set(args.cohort.split(","))
    rows = [
        r for r in json.loads(args.panel.read_text())["rows"] if r["cohort"] in groups
    ]
    if not rows:
        parser.error("empty cohort")
    for case in rows:
        output = args.output / f"{case['id']}.json"
        if output.exists():
            continue
        if case["kind"] == "dense":
            stages = dense(case, args.cache_state, launch_details=args.launch_details)
        elif case["kind"] == "gdn":
            stages = gdn(case)
        elif case["kind"] == "kda":
            stages = kda(case)
        else:
            raise ValueError(f"no independent primitive for {case['kind']}")
        persist(
            output,
            {
                "case": case,
                "vllm": vllm.__version__,
                "cache_state": args.cache_state,
                "latency_us": sum(r["us"] for r in stages),
                "stages": stages,
            },
        )
        print("PRIMITIVE", case["id"], flush=True)


if __name__ == "__main__":
    main()
