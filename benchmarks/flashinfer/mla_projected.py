"""B200 vLLM absorbed decode from post-RoPE queries to projected head values."""

from math import ceil
from types import SimpleNamespace
import torch
from vllm.model_executor.layers.attention.mla_attention import (
    MLAAttention,
    split_kv_b_proj,
)
from vllm.v1.attention.selector import get_attn_backend
from benchmarks.flashinfer import mla_fp8

OPTS = dict(device="cuda", dtype=torch.bfloat16)


class Projections:
    def __init__(self, tokens, heads):
        self.num_heads = heads
        self.kv_lora_rank = 512
        self.v_head_dim = 128
        self.is_aiter_triton_fp4_bmm_enabled = False
        self.is_aiter_triton_fp8_bmm_enabled = False
        self.is_amx_bmm_enabled = False
        # Keep both views of the original vLLM [H*256,512] BF16 weight.
        weight = torch.randn(heads * 256, 512, **OPTS) * 512**-0.5
        self.proj = SimpleNamespace(quant_method=None, weight=weight)
        wk, wv = split_kv_b_proj(self.proj, torch.bfloat16, 512, heads, 128, 128)
        self.W_UK_T = wk.permute(1, 2, 0)
        self.W_UV = wv.transpose(0, 1)
        self.q = torch.randn(tokens, heads, 192, **OPTS)
        self.out = torch.empty(tokens, heads * 128, **OPTS)

    def absorb(self):
        content = self.q[..., :128].transpose(0, 1)
        result = self.q.new_empty(self.q.shape[0], self.num_heads, 512)
        torch.bmm(content, self.W_UK_T, out=result.transpose(0, 1))
        return result

    def _v_up_proj(self, x, out):
        MLAAttention._v_up_proj(self, x, out)

    def project_values(self, x):
        self._v_up_proj(x, self.out)
        return self.out


class Decode(Projections):
    def __init__(self, b, h, k, fp8, quant):
        super().__init__(b, h)
        self.b, self.h, self.k, self.fp8 = b, h, k, fp8
        self.qk_nope_head_dim = 128
        self.qk_rope_head_dim = 64
        self.use_pcp = False
        self.kv_cache_dtype = "fp8_e4m3" if fp8 else "auto"
        self._decode_concat_quant_fp8_op = quant
        self._q_scale_float = mla_fp8.QS if fp8 else 1.0
        self._k_scale_float = mla_fp8.KS if fp8 else 1.0
        self._q_scale = torch.tensor(self._q_scale_float, device="cuda")
        self._k_scale = torch.tensor(self._k_scale_float, device="cuda")
        selected = get_attn_backend(
            576, torch.bfloat16, self.kv_cache_dtype, use_mla=True, num_heads=h
        )
        if selected.get_name() != "FLASHINFER_MLA":
            raise ValueError(selected.get_name())
        self.impl = selected.get_impl_cls()(
            h,
            576,
            192**-0.5,
            1,
            None,
            None,
            self.kv_cache_dtype,
            None,
            "decoder",
            None,
            q_lora_rank=None,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            qk_head_dim=192,
            v_head_dim=128,
            kv_b_proj=self.proj,
        )
        self.q_pad_num_heads = self.impl.q_pad_num_heads
        if self.q_pad_num_heads is not None:
            raise ValueError("unmodeled padded projection")
        pages = ceil(k / 64)
        self.table = torch.randperm(
            b * pages, device="cuda", dtype=torch.int32
        ).reshape(b, pages)
        self.table = torch.nn.functional.pad(self.table, (0, pages % 2))
        self.slots = self.table[:, pages - 1].long() * 64 + (k - 1) % 64
        self.new = torch.randn(b, 576, **OPTS)
        self.latent = self.new[:, :512]
        self.rope = self.new[:, None, 512:]
        self.cache = torch.randn(b * pages, 64, 576, **OPTS)
        if fp8:
            cache8 = torch.empty_like(self.cache, dtype=mla_fp8.FP8)
            for dst, src in zip(cache8.split(256), self.cache.split(256)):
                dst.copy_(src / mla_fp8.KS)
            self.cache = cache8
        self.meta = SimpleNamespace(
            causal=True,
            num_actual_tokens=b,
            num_decodes=b,
            num_prefills=0,
            num_decode_tokens=b,
            max_seq_len=k,
            decode=SimpleNamespace(
                block_table=self.table,
                seq_lens=torch.full((b,), k, device="cuda", dtype=torch.int32),
                max_query_len=1,
            ),
        )
        self.write()
        self.parts = (self.absorb(), self.q[..., 128:])
        self.query = self.prepare()
        self.worker_output = self.core()

    def write(self):
        mla_fp8.update(
            self.latent, self.rope, self.cache, self.slots, self._k_scale, self.fp8
        )

    def prepare(self):
        return mla_fp8.prepare(
            self.parts, self._decode_concat_quant_fp8_op, self._q_scale, self.fp8
        )

    def core(self):
        return self.impl.forward_mqa(self.query, self.cache, self.meta, self)[0]

    def run(self):
        self.write()
        return MLAAttention.forward_impl(
            self, self.q, self.latent, self.rope, self.cache, self.meta, self.out
        )

    def verify(self):
        actual = self.run().view(self.b, self.h, 128).clone()
        torch.testing.assert_close(
            actual, self.project_values(self.core()).view_as(actual), atol=0, rtol=0
        )
        encoded = (self.new / self._k_scale).to(mla_fp8.FP8) if self.fp8 else self.new
        torch.testing.assert_close(
            self.cache.view(-1, 576).view(torch.uint8)[self.slots],
            encoded.view(torch.uint8),
            atol=0,
            rtol=0,
        )
        checked = misses = 0
        worst = expanded_delta = 0.0
        for i, j in sorted({(0, 0), (self.b - 1, self.h - 1)}):
            # Use the input weight independently of the BMM views.
            wk, wv = self.proj.weight.view(self.h, 256, 512)[j].double().split(128)
            q = self.q[i, j].double()
            stored = self.cache.view(torch.uint8)[
                self.table[i, : ceil(self.k / 64)].long()
            ].view(self.cache.dtype)
            rows = stored.flatten(0, 1)[: self.k].double() * self._k_scale_float
            c, kr = rows.split((512, 64), dim=1)
            expanded_k = c @ wk.T
            expanded_v = c @ wv.T
            scores = (expanded_k @ q[:128] + kr @ q[128:]) * 192**-0.5
            expanded = scores.softmax(0) @ expanded_v
            # In E4M3 decode the absorbed Q (including RoPE) is rounded before QK.
            q_abs = (q[:128] @ wk).bfloat16()
            reference_q = torch.cat((q_abs, q[128:].bfloat16()))
            if self.fp8:
                reference_q = (reference_q / self._q_scale).to(mla_fp8.FP8)
            ref = (
                (rows @ (reference_q.double() * self._q_scale_float)) * 192**-0.5
            ).softmax(0) @ expanded_v
            obs = actual[i, j].double()
            if not torch.isfinite(obs).all():
                raise ValueError("nonfinite projected output")
            expected = ref if self.fp8 else expanded
            misses += (
                (
                    ~torch.isclose(
                        obs,
                        expected,
                        atol=0.045 if self.fp8 else 0.009,
                        rtol=0.07 if self.fp8 else 0.025,
                    )
                )
                .sum()
                .item()
            )
            checked += expected.numel()
            worst = max(worst, (obs - expected).abs().max().item())
            expanded_delta = max(expanded_delta, (obs - expanded).abs().max().item())
        return dict(
            checked=checked,
            misses=misses,
            max_abs=worst,
            max_abs_unrounded_expanded=expanded_delta,
        )
