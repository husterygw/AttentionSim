"""Measure recurrence with independent accepted-prefix and state slots."""

import argparse
from pathlib import Path

from harness.native import persist


def gdn(b, q, naccepted):
    import torch
    from vllm import _custom_ops as ops

    heads, dim = 32, 128
    options = dict(device="cuda", dtype=torch.bfloat16)
    mixed = torch.rand(b * q, (2 * 16 + heads) * dim, **options) * 0.125
    alpha = torch.zeros(b * q, heads, **options)
    beta = torch.zeros_like(alpha)
    log_a = torch.zeros(heads, device="cuda")
    bias = torch.zeros_like(log_a)
    slots = torch.arange(1, b * q + 1, device="cuda", dtype=torch.int32).reshape(b, q)
    offsets = torch.arange(0, (b + 1) * q, q, device="cuda", dtype=torch.int32)
    accepted = torch.full((b,), naccepted, device="cuda", dtype=torch.int32)
    state = torch.zeros(1 + b * q, heads, dim, dim, device="cuda")
    gate = torch.full((b * q, heads, dim), 0.25, **options)
    weight = torch.ones(dim, **options)
    out = torch.empty_like(gate)

    def operation():
        return ops.fused_gdn_decode_post_conv_mtp(
            mixed,
            alpha,
            beta,
            log_a,
            bias,
            slots,
            offsets,
            accepted,
            state,
            gate,
            weight,
            out,
        )

    return operation


def kda(b, q, naccepted):
    import torch
    from vllm.models.kimi_k3.nvidia.ops.third_party.kda import fused_recurrent_kda

    heads, dim = 96, 128
    options = dict(device="cuda", dtype=torch.bfloat16)
    query = torch.rand(1, b * q, heads, dim, **options) * 0.125
    key, value = query.clone(), query.clone()
    gate = torch.zeros_like(query)
    beta = torch.zeros(1, b * q, heads, **options)
    log_a = torch.zeros(heads, device="cuda")
    bias = torch.zeros(heads * dim, device="cuda")
    slots = torch.arange(1, b * q + 1, device="cuda", dtype=torch.int32).reshape(b, q)
    offsets = torch.arange(0, (b + 1) * q, q, device="cuda", dtype=torch.int32)
    accepted = torch.full((b,), naccepted, device="cuda", dtype=torch.int32)
    state = torch.zeros(1 + b * q, heads, dim, dim, device="cuda")
    out = torch.empty_like(query)

    def operation():
        return fused_recurrent_kda(
            query,
            key,
            value,
            gate,
            beta,
            log_a,
            bias,
            -5.0,
            state,
            offsets,
            slots,
            accepted,
            out,
        )

    return operation


def main():
    import torch
    import vllm

    from harness.collect.mla_worker_decode import kernel_timings
    from harness.collect.worker_attention_boundaries import SPEC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("gdn", "kda"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if vllm.__version__ != "0.32.0" or torch.cuda.get_device_name() != "NVIDIA B200":
        parser.error("requires local vLLM 0.32.0 and B200")
    rows = []
    for b in (1, 3, 5, 8, 12, 16):
        for accepted in (1, 2, 3, 4):
            q = 4
            operation = {"gdn": gdn, "kda": kda}[args.family](b, q, accepted)
            stages = [
                x
                for x in kernel_timings(operation, launch_details=True)
                if SPEC[args.family].search(x["kernel"])
            ]
            if len(stages) != 1:
                raise ValueError(f"expected the native {args.family} transition")
            rows.append(
                dict(
                    family=args.family,
                    batch=b,
                    draft_query_tokens=q,
                    accepted_prefix=accepted,
                    stage=stages[0],
                )
            )
    persist(args.output, rows)


if __name__ == "__main__":
    main()
