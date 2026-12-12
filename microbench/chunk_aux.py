"""Independent auxiliary kernels and isolated FlashKDA tail/checkpoint experiments."""

import argparse
from pathlib import Path
import torch
import triton
import triton.language as tl
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist
from benchmarks.vllm.chunk_resource import Case
from microbench.chunk_stages import isolate


@triton.jit
def _silu_gate(x, z, w, out):
    # Worker uses 8 head rows per two-warp CTA. z is a projection slice.
    rows = tl.program_id(0) * 8 + tl.arange(0, 8)
    d = tl.arange(0, 128)
    idx = rows[:, None] * 128 + d[None, :]
    gate_idx = idx + rows[:, None] // 32 * 8192
    a = tl.load(x + idx).to(tl.float32)
    g = tl.load(z + gate_idx).to(tl.float32)
    weight = tl.load(w + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a, 1) * (1.0 / 128) + 1.0e-6)
    tl.store(out + idx, a * inv[:, None] * weight[None, :] * (g * tl.sigmoid(g)))


def collect():
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
    from vllm.model_executor.layers.mamba.kda_checkpoint import FlashKDAPrefillCheckpointExporter
    from vllm.third_party.flash_linear_attention.ops.kda import rms_norm_gated
    from benchmarks.vllm.delta_prefill_module import Case as Module

    rows = []
    for b in (1, 2, 3, 6):
        for q in (35, 144, 560):
            for cp in (False, True):
                c = Case("kda", [q] * b, 96, offsets=[16] * b if cp else None)
                row = dict(b=b, q=q, checkpoint=cp, samples=isolate(c))
                if cp:
                    slots = torch.arange(1, b + 1, device="cuda", dtype=torch.int32)
                    ck = MambaPrefillCheckpointMetadata(c.offsets, slots)
                    conv = torch.zeros(b + 1, 3, 36864, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                    states = torch.zeros(b + 1, 96, 128, 128, device="cuda")
                    x = torch.rand(b * q, 49376, dtype=torch.bfloat16, device="cuda")

                    def operation():
                        FlashKDAPrefillCheckpointExporter().export(
                            ck,
                            raw_qkv=x[:, :36864],
                            conv_state=conv,
                            recurrent_checkpoint=c.ck,
                            recurrent_state=states,
                            cu_seqlens=c.cu,
                        )

                    row["samples"]["export"] = kernel_timings(operation, launch_details=True)[-1][
                        "samples_us"
                    ]
                    for i in range(b):
                        torch.testing.assert_close(conv[i + 1].T, x[i * q + 13 : i * q + 16, :36864])
                        torch.testing.assert_close(states[i + 1], c.ck[i])
                rows.append(row)

    aux = []
    for h in (64, 96):
        for n in (24, 256, 2048, 4096):
            m = Module("kda", 1, n, h, 256, 1)
            x = m.parts[0]
            z = torch.randn_like(m.out)
            conv = kernel_timings(lambda: m.convolve(x), launch_details=True)

            if h == 64:
                # Worker projects QKV and z together, so the gate is strided.
                core = torch.randn(n, 32, 128, device="cuda", dtype=torch.bfloat16)
                gate_z = torch.randn(n, 12288, device="cuda", dtype=torch.bfloat16)[:, 8192:].view(n, 32, 128)
                gate_out = torch.empty_like(core)

            def gate():
                if h == 96:
                    return rms_norm_gated(m.out, z, m.norm, None, "sigmoid", eps=1e-5)
                return _silu_gate[(n * 4,)](core, gate_z, m.norm, gate_out, num_warps=2)

            m.out.normal_()
            gate()
            if h == 64:
                from vllm.model_executor.layers.layernorm import RMSNormGated

                expected = RMSNormGated.forward_static(
                    core, gate_z, m.norm, 1e-6, torch.bfloat16, activation="silu"
                )
                torch.testing.assert_close(gate_out, expected, atol=0.002, rtol=0.01)
            times = kernel_timings(gate, launch_details=True)
            for a in (conv[-1], times[-1]):
                print(n, h, a["kernel"][:70], a["launch"], a["samples_us"], flush=True)
            aux.append(
                dict(
                    tokens=n,
                    heads=h,
                    conv=conv[-1]["samples_us"],
                    gate=times[-1]["samples_us"],
                    gate_launch=times[-1]["launch"],
                )
            )
    return dict(kda=rows, vector=aux)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with torch.inference_mode():
        persist(parser.parse_args().out, collect())
