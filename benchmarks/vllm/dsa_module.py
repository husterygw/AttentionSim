"""Single-rank NVIDIA DeepSeek-V3.2 attention with real index and main caches."""

from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
import vllm.models.deepseek_v32.attention as native
from vllm import _custom_ops as ops
from vllm.forward_context import set_forward_context

from benchmarks.flashinfer.mla_gated import OPTS, runtime
from benchmarks.vllm import dsa_indexer


def layer(cfg, token_capacity=128):
    hf = cfg.model_config.hf_text_config
    cfg.scheduler_config.max_num_seqs = 128
    cfg.model_config.max_model_len = dsa_indexer.CAPACITY
    hf.index_topk, hf.index_n_heads, hf.index_head_dim = 2048, 64, 128
    hf.q_lora_rank, hf.rms_norm_eps = 1536, 1e-6
    hf.rope_parameters = dict(
        rope_type="yarn",
        rope_theta=10000,
        factor=40.0,
        beta_fast=32,
        beta_slow=1,
        mscale=1.0,
        mscale_all_dim=1.0,
        original_max_position_embeddings=4096,
    )
    prior = torch.get_default_dtype()
    torch.manual_seed(42371)
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            ids = torch.empty((token_capacity, 2048), dtype=torch.int32)
            op = native.DeepseekV32Attention(cfg, hf, "model.layers.0.self_attn", ids)
            for name, p in op.named_parameters():
                if p.ndim > 1:
                    p.normal_(std=p.shape[-1] ** -0.5)
                elif name.endswith("bias"):
                    p.zero_()
                else:
                    p.fill_(1)
            op.process_weights_after_loading(torch.bfloat16)
            return op
    finally:
        torch.set_default_dtype(prior)


class Case:
    def __init__(self, cfg, op, b, n, seed):
        self.cfg, self.op, self.b, self.n = cfg, op, b, n
        ix = self.ix = dsa_indexer.Case(cfg, b, n, seed)
        self.x = torch.randn(b, 7168, **OPTS)
        self.pos = torch.full((b,), n - 1, device="cuda", dtype=torch.long)
        self.cache = torch.randn(ix.table.numel(), 64, 576, **OPTS)
        op.bind_kv_cache(self.cache.unsqueeze(1))
        op.indexer.k_cache.bind_kv_cache(ix.cache.unsqueeze(1))
        self.meta = SimpleNamespace(
            num_actual_tokens=b,
            num_decodes=b,
            num_decode_tokens=b,
            num_prefills=0,
            prefill=None,
            block_table=ix.table,
            block_size=64,
            req_id_per_token=torch.arange(b, device="cuda", dtype=torch.int32),
        )

    def context(self):
        ix, op = self.ix, self.op
        index = op.indexer.k_cache.prefix
        return set_forward_context(
            {op.layer_name: self.meta, index: ix.meta},
            self.cfg,
            num_tokens=self.b,
            slot_mapping={
                name: ix.meta.slot_mapping for name in (op.layer_name, index)
            },
        )

    def run(self):
        return self.op(self.pos, self.x)

    def calls(self):
        """Save actual operands on an untimed forward. Replay each named primitive alone."""
        calls, operands = {}, {}

        def save(obj, attr, stage):
            fn = getattr(obj, attr)

            def record(*args, **kwargs):
                key = stage
                if stage == "bmm":
                    key = "v_up" if "out" in kwargs else "q_absorb"
                if key in calls:
                    raise ValueError(f"duplicate stage {key}")
                calls[key] = partial(fn, *args, **kwargs)
                operands[key] = (args, kwargs)
                return fn(*args, **kwargs)

            stack.enter_context(patch.object(obj, attr, record))

        op = self.op
        with ExitStack() as stack:
            for attr in ("fused_norm_rope", "fused_q", "sparse_attn_indexer"):
                save(native, attr, attr)
            for obj, stage in [
                (op.fused_qkv_a_proj, "input_proj"),
                (op.q_b_proj, "q_proj"),
                (op.indexer.wk_weights_proj, "index_kw_proj"),
                (op.indexer.wq_b, "index_q_proj"),
                (op.o_proj, "output_proj"),
            ]:
                save(obj, "forward", stage)
            save(torch, "bmm", "bmm")
            save(ops, "concat_mla_q", "concat_q")
            save(op.impl, "forward_mqa", "core_with_concat")
            self.run()
        return calls, operands

    def verify(self, operands):
        op, ix = self.op, self.ix
        slots = ix.meta.slot_mapping.long()
        table = ix.table.long()
        offsets = slots % 64
        pages = slots // 64
        # Poison both current slots. Every invocation must rewrite today's state.
        self.cache.view(-1, 576)[slots] = float("nan")
        packed = ix.cache.view(-1, 8448)
        packed[:, 8192:].view(torch.float32)[pages, offsets] = float("nan")
        output = self.run()
        selected = op.topk_indices_buffer[: self.b]
        k = min(2048, self.n)
        ids = selected[:, :k].long()
        ordered = ids.sort(dim=1).values
        assert (ids >= 0).all() and (ids < self.n).all()
        assert (ordered[:, 1:] > ordered[:, :-1]).all() and (
            selected[:, k:] == -1
        ).all()
        ixargs = operands["sparse_attn_indexer"][0]
        q_index, w_index = ixargs[3], ixargs[6]

        # Use BF16-rounded projection results to isolate subsequent numerical errors.
        def rotate(v, cache, neox=False):
            cos, sin = cache[self.n - 1].double().chunk(2)
            a, b = v.chunk(2, dim=-1) if neox else (v[..., ::2], v[..., 1::2])
            x, y = a * cos - b * sin, b * cos + a * sin
            return (
                torch.cat((x, y), -1) if neox else torch.stack((x, y), -1).flatten(-2)
            )

        def rms(v):
            return v * (v.square().mean() + 1e-6).rsqrt()

        worst = 0.0
        for i in sorted({0, self.b - 1}):
            x = self.x[i].float()
            qa, kv, kpe = (
                (op.fused_qkv_a_proj.weight.float() @ x)
                .bfloat16()
                .double()
                .split((1536, 512, 64))
            )
            last = torch.cat(
                (
                    rms(kv) * op.kv_a_layernorm.weight,
                    rotate(kpe, op.rotary_emb.cos_sin_cache),
                )
            )
            torch.testing.assert_close(
                self.cache.view(-1, 576)[slots[i]].double(),
                last,
                atol=0.032,
                rtol=0.025,
            )
            ik = (
                (op.indexer.wk_weights_proj.weight[:128].float() @ x)
                .bfloat16()
                .double()
            )
            ik = (ik - ik.mean()) * (
                ik.var(unbiased=False) + 1e-6
            ).rsqrt() * op.indexer.k_norm.weight + op.indexer.k_norm.bias
            ik = torch.cat(
                (rotate(ik[:64], op.indexer_rope_emb.cos_sin_cache, True), ik[64:])
            )
            block = packed[table[i]]
            keys = (
                block[:, :8192]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .reshape(-1, 128)[: self.n]
                .double()
            )
            scales = (
                block[:, 8192:]
                .contiguous()
                .view(torch.float32)
                .reshape(-1)[: self.n]
                .double()
            )
            torch.testing.assert_close(
                keys[-1] * scales[-1], ik, rtol=0.067, atol=0.012
            )
            if k < self.n:
                scores = (
                    (keys @ q_index[i].double().T).clamp_min(0) @ w_index[i].double()
                ) * scales
                tol = 1e-5
                cutoff = scores.topk(k).values[-1]
                assert scores[ids[i]].min() >= cutoff - tol
                assert torch.isin(
                    torch.nonzero(scores > cutoff + tol).flatten(), ids[i]
                ).all()
            q = (
                (
                    op.q_b_proj.weight.float()
                    @ (rms(qa) * op.q_a_layernorm.weight).bfloat16().float()
                )
                .bfloat16()
                .double()
                .view(128, 192)
            )
            rows = self.cache.view(-1, 576)[
                table[i, ids[i] // 64] * 64 + ids[i] % 64
            ].double()
            w = op.kv_b_proj.weight.view(128, 256, 512).double()
            q_latent = torch.einsum("hp,hpl->hl", q[:, :128], w[:, :128])
            full_q = torch.cat(
                (q_latent, rotate(q[:, 128:], op.rotary_emb.cos_sin_cache)), -1
            )
            latent = (full_q @ rows.T * op.impl.scale).softmax(-1) @ rows[:, :512]
            values = torch.einsum("hl,hpl->hp", latent, w[:, 128:])
            ref = op.o_proj.weight.float() @ values.flatten().float()
            torch.testing.assert_close(output[i].float(), ref, rtol=0.06, atol=0.037)
            worst = max(worst, (output[i].float() - ref).abs().max().item())
        return dict(checked_rows=len({0, self.b - 1}), max_abs=worst)
