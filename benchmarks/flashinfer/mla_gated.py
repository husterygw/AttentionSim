"""Native single-rank K3 MLA layer, synthetic BF16 weights and private paged state."""

from contextlib import contextmanager, ExitStack
from math import ceil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from vllm.distributed import (
    init_distributed_environment,
    ensure_model_parallel_initialized,
    destroy_model_parallel,
    destroy_distributed_environment,
)
from vllm.forward_context import set_forward_context
from vllm.models.kimi_k3.nvidia.mla import MultiHeadLatentAttention
from vllm.models.kimi_k3.nvidia.low_latency_gemm import enable_kimi_k3_low_latency_gemm
from benchmarks.flashinfer.mla_prefill import environment

OPTS = dict(device="cuda", dtype=torch.bfloat16)


@contextmanager
def runtime(quant_config=None):
    with ExitStack() as stack:
        cfg = stack.enter_context(environment(quant_config=quant_config))
        folder = stack.enter_context(TemporaryDirectory())
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method="file://" + folder + "/init",
            backend="nccl",
        )
        stack.callback(destroy_distributed_environment)
        ensure_model_parallel_initialized(1, 1)
        stack.callback(destroy_model_parallel)
        stack.enter_context(torch.inference_mode())
        yield cfg


def layer(cfg, heads):
    prior = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            op = MultiHeadLatentAttention(
                SimpleNamespace(rms_norm_eps=1e-5),
                7168,
                heads,
                128,
                64,
                128,
                1536,
                512,
                use_output_gate=True,
                cache_config=cfg.cache_config,
                prefix=f"layers.{heads}.self_attn",
                aux_stream=torch.cuda.Stream(),
                use_rope=False,
            )
            for p in op.parameters():
                if p.ndim == 1:
                    p.fill_(1.0)
                else:
                    p.normal_(std=p.shape[-1] ** -0.5)
            op.process_weights_after_loading(torch.bfloat16)
            enable_kimi_k3_low_latency_gemm(op, torch.bfloat16)
            return op
    finally:
        torch.set_default_dtype(prior)


class Case:
    def __init__(self, cfg, op, batch, kv, *, page_size=64):
        self.cfg, self.op, self.b, self.k = cfg, op, batch, kv
        self.x = torch.randn(batch, 7168, **OPTS)
        self.positions = torch.full((batch,), kv - 1, device="cuda", dtype=torch.long)
        pages = ceil(kv / page_size)
        self.table = torch.randperm(
            batch * pages, device="cuda", dtype=torch.int32
        ).view(batch, pages)
        self.slots = self.table[:, -1].long() * page_size + (kv - 1) % page_size
        self.cache = torch.randn(batch * pages, page_size, 576, **OPTS)
        op.bind_kv_cache(self.cache.unsqueeze(1))
        self.meta = SimpleNamespace(
            causal=True,
            num_actual_tokens=batch,
            num_decodes=batch,
            num_prefills=0,
            num_decode_tokens=batch,
            max_seq_len=kv,
            decode=SimpleNamespace(
                block_table=torch.nn.functional.pad(self.table, (0, -pages % (128 // page_size))),
                seq_lens=torch.full((batch,), kv, device="cuda", dtype=torch.int32),
                max_query_len=1,
            ),
        )

    def context(self):
        name = self.op.layer_name
        return set_forward_context(
            {name: self.meta},
            self.cfg,
            num_tokens=self.b,
            slot_mapping={name: self.slots},
        )

    def run(self):
        return self.op(self.positions, self.x)

    def stages(self):
        """Isolate the native operations with their production operand strides."""
        from vllm.models.kimi_k3.nvidia.mla import _gate_sigmoid_mul, fused_q_kv_rmsnorm

        op, x, h = self.op, self.x, self.op.num_local_heads
        weight = op.fused_qkv_a_g_proj.weight
        if self.b < 512:

            def input_proj():
                return op._unquantized_gemm(x, weight[:2112])

            def gate_proj():
                return op._unquantized_gemm(x, weight[2112:])

            qkv, gate = input_proj(), gate_proj()
            projections = dict(input_proj=input_proj, gate_proj=gate_proj)
        else:

            def fused_proj():
                return op.fused_qkv_a_g_proj(x)[0]

            qkv, gate = fused_proj().split([2112, h * 128], -1)
            projections = dict(input_gate_proj=fused_proj)

        qc, kc, kp = qkv.split([1536, 512, 64], -1)

        def norm():
            return fused_q_kv_rmsnorm(
                qc,
                kc,
                op.q_a_layernorm.weight,
                op.kv_a_layernorm.weight,
                op.rms_norm_eps,
            )

        qn, kn = norm()

        def q_proj():
            return op.q_b_proj(qn)[0]

        q = q_proj().view(-1, h, 192)

        def absorb():
            return torch.bmm(q[..., :128].transpose(0, 1), op.W_UK_T).transpose(0, 1)

        qa = absorb()

        def pack():
            return op._decode_concat_cache(
                qa, q[..., 128:], kn, kp[:, None], None, None, self.slots
            )

        prepared = pack()

        def core():
            return op.impl.forward_mqa(prepared, self.cache, self.meta, op)[0]

        latent = core()
        values = torch.empty(self.b, h * 128, **OPTS)

        def v_up():
            op._v_up_proj(latent, values)

        v_up()

        def gate_mul():
            return _gate_sigmoid_mul(values, gate)

        gated = gate_mul()

        def output_proj():
            return op.o_proj(gated)[0]

        return dict(
            **projections,
            norm=norm,
            q_proj=q_proj,
            q_absorb=absorb,
            pack_cache=pack,
            core=core,
            v_up=v_up,
            gate_mul=gate_mul,
            output_proj=output_proj,
        )

    def verify(self):
        """Expanded FP64 attention and per-channel gate on independent inputs."""
        op, h = self.op, self.op.num_local_heads
        actual = self.run()
        checked = 0
        worst = 0.0
        for i in sorted({0, self.b - 1}):
            x = self.x[i].double()

            def rms(v, weight):
                return (
                    v
                    * torch.rsqrt(v.square().mean() + op.rms_norm_eps)
                    * weight.double()
                )

            w = op.fused_qkv_a_g_proj.weight
            q0, c0, kp = (w[:2112].double() @ x).split([1536, 512, 64])
            q = (
                op.q_b_proj.weight.double() @ rms(q0, op.q_a_layernorm.weight)
            ).reshape(h, 192)
            last = torch.cat((rms(c0, op.kv_a_layernorm.weight), kp))
            cache = self.cache[self.table[i].long()].flatten(0, 1)[: self.k].double()
            torch.testing.assert_close(cache[-1], last, atol=0.035, rtol=0.025)
            cache[-1] = last
            wkv = op.kv_b_proj.weight.view(h, 256, 512)
            heads = []
            for j in range(h):
                wk, wv = wkv[j].double().split(128)
                # Explicit expanded K/V in bounded token blocks; preserve the NoPE segment.
                keys = cache[:, :512] @ wk.T
                logits = (keys @ q[j, :128] + cache[:, 512:] @ q[j, 128:]) * 192**-0.5
                heads.append(logits.softmax(0) @ (cache[:, :512] @ wv.T))
            gate = (w[2112:].double() @ x).sigmoid()
            ref = op.o_proj.weight.double() @ (torch.cat(heads) * gate)
            torch.testing.assert_close(actual[i].double(), ref, atol=0.023, rtol=0.035)
            checked += ref.numel()
            worst = max(worst, (actual[i].double() - ref).abs().max().item())
        return dict(checked=checked, max_abs=worst)
