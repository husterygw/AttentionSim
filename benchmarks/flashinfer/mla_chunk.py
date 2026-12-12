"""Direct single-device BF16 vLLM MLA forward and a prepared-core replay."""

from math import ceil
from types import SimpleNamespace

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.attention import mla_attention as mla
from vllm.model_executor.layers.utils import default_unquantized_gemm
from vllm.v1.attention.backends.mla.prefill import get_mla_prefill_backend
from vllm.v1.attention.selector import get_attn_backend

from benchmarks.flashinfer.mla_fp8 import FP8, update
from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum
from benchmarks.flashinfer.mla_prefill import classify

OPTS = dict(device="cuda", dtype=torch.bfloat16)


class Projection:
    """The unquantized vLLM linear boundary, with a single reused weight."""

    def __init__(self, h):
        self.weight = torch.randn(h * 256, 512, **OPTS) * (512**-0.5)

    def __call__(self, x):
        return default_unquantized_gemm(self, x, self.weight), None


class Operator:
    def __init__(
        self, cfg, shape, workspace=None, state=None, *, mode="bf16", cache_scale=1.0,
        page_size=64,
    ):
        b, h, p, q = self.shape = shape
        if mode not in ("bf16", "fp8_cache", "fp8_compute"):
            raise ValueError(mode)
        self.low = mode == "fp8_compute"
        self.quant_cache = mode != "bf16"
        self.storage = "fp8_e4m3" if self.quant_cache else "auto"
        cfg.cache_config.cache_dtype = self.storage
        cfg.attention_config.use_prefill_query_quantization = self.low
        cfg.attention_config.mla_prefill_backend = (
            MLAPrefillBackendEnum.TRTLLM_RAGGED if self.low else None
        )
        mla.backend_supports_prefill_query_quantization.cache_clear()
        top, phase = classify(cfg, b, h, q)
        cls = get_attn_backend(
            576, torch.bfloat16, self.storage, use_mla=True, num_heads=h
        )
        self.backend = get_mla_prefill_backend(cfg)(
            h, 192**-0.5, 512, 128, 64, 128, cfg
        )
        self.compute_dtype = (
            mla.MLACommonMetadataBuilder.determine_prefill_query_data_type(
                cfg, torch.bfloat16
            )
        )
        if (
            cls.get_name(),
            top,
            phase,
            self.backend.get_name(),
            self.compute_dtype,
        ) != (
            "FLASHINFER_MLA",
            "FLASHINFER_MLA",
            "prefill",
            "TRTLLM_RAGGED" if self.low else "FLASH_ATTN",
            FP8 if self.low else torch.bfloat16,
        ):
            raise ValueError("unexpected vLLM route")
        if state is None:
            pages = ceil((p + q) / page_size)
            table = torch.randperm(b * pages, device="cuda", dtype=torch.int32).reshape(
                b, pages
            )
            cache = torch.randn(b * pages, page_size, 576, **OPTS)
            if self.quant_cache:
                cache = (cache / cache_scale).to(FP8)
            state = table, cache, Projection(h)
        self.table, self.cache, self.project = self.state = state
        self.impl = cls.get_impl_cls()(
            h,
            576,
            192**-0.5,
            1,
            None,
            None,
            self.storage,
            None,
            "decoder",
            None,
            q_lora_rank=None,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            qk_head_dim=192,
            v_head_dim=128,
            kv_b_proj=self.project,
        )
        self.q = torch.randn(b * q, h, 192, **OPTS)
        self.packed = torch.randn(b * q, 576, **OPTS)
        self.latent, self.rope = self.packed.split([512, 64], dim=-1)
        self.rope = self.rope.unsqueeze(1)
        self.scale = torch.tensor(float(cache_scale), device="cuda")
        self.prepared_q = self.q.to(self.compute_dtype)
        pos = torch.arange(p, p + q, device="cuda")
        self.slots = (self.table[:, pos // page_size].long() * page_size + pos % page_size).flatten()
        starts = torch.arange(b + 1, dtype=torch.int32) * q
        capacity = (
            workspace
            or mla.MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(
                cfg
            )
        )
        device = torch.device("cuda")
        self.context = mla.build_mla_chunked_context_metadata(
            context_lens_cpu=torch.full((b,), p, dtype=torch.int32),
            prefill_query_start_loc_cpu=starts,
            chunked_prefill_workspace=torch.empty(
                capacity, 576, device="cuda", dtype=self.compute_dtype
            ),
            chunked_prefill_workspace_size=capacity,
            block_size=page_size,
            align_chunk_to_block=True,
            device=device,
            dcp_world_size=1,
            dcp_local_block_size=page_size,
            dcp_virtual_block_size=page_size,
        )
        pre = SimpleNamespace(
            chunked_context=self.context,
            block_table=self.table,
            q_data_type=self.compute_dtype,
            prefill_backend=self.backend,
            query_start_loc=starts.cuda(),
            max_query_len=q,
            query_lens_cpu=torch.full((b,), q, dtype=torch.int32),
            output_dtype=torch.bfloat16,
        )
        self.backend.prepare_metadata(pre)
        self.meta = SimpleNamespace(prefill=pre)
        self.out = torch.empty(b * q, h, 128, **OPTS)
        self.current = self.expand(self.latent, self.rope)
        self.history = []
        for chunk in self.context.chunks if self.context else ():
            self.gather(chunk)
            data = self.context.workspace[: chunk.num_context_tokens]
            self.history.append(
                self.expand(data[:, :512], data[:, None, 512:], history=True)
            )

    def gather(self, chunk):
        if self.low:
            ops.cp_gather_cache(
                src_cache=self.cache,
                dst=self.context.workspace[: chunk.num_context_tokens],
                block_table=self.table[chunk.request_slice],
                cu_seq_lens=chunk.cu_seq_lens,
                batch_size=chunk.num_requests,
                seq_starts=chunk.starts,
            )
            return
        ops.gather_and_maybe_dequant_cache(
            src_cache=self.cache,
            dst=self.context.workspace,
            block_table=self.table[chunk.request_slice],
            cu_seq_lens=chunk.cu_seq_lens,
            token_to_seq=chunk.token_to_seq,
            num_tokens=chunk.num_context_tokens,
            kv_cache_dtype=self.storage,
            scale=self.scale,
            seq_starts=chunk.starts,
        )

    def expand(self, latent, rope, history=False):
        latent = latent.to(self.project.weight.dtype)
        kv = self.project(latent)[0].view(-1, self.shape[1], 256)
        if self.low and history:
            kv = kv.to(FP8)
        k = self.impl._concat_k_nope_k_pe(kv[:, :, :128], rope)
        return k.to(self.compute_dtype), kv[:, :, 128:].to(self.compute_dtype)

    def update(self):
        update(
            self.latent, self.rope, self.cache, self.slots, self.scale, self.quant_cache
        )

    def forward(self):
        self.impl.forward_mha(
            self.q, self.latent, self.rope, self.cache, self.meta, self.scale, self.out.flatten(1)
        )
        return self.out

    def total(self):
        self.update()
        return self.forward()

    def suffix(self):
        k, v = self.current
        return self.backend.run_prefill_new_tokens(
            q=self.prepared_q, k=k, v=v, return_softmax_lse=self.context is not None
        )

    def history_attention(self, i):
        chunk = self.context.chunks[i]
        k, v = self.history[i]
        return self.backend.run_prefill_context_chunk(
            chunk=chunk, q=self.prepared_q[chunk.token_slice], k=k, v=v
        )

    def core(self):
        if not self.context:
            return self.suffix()
        suffix, slse = self.suffix()
        for i, chunk in enumerate(self.context.chunks):
            partial, lse = self.history_attention(i)
            if len(self.history) == 1:
                prefix, plse = partial, lse
            else:
                if i == 0:
                    prefix, plse = mla.init_mla_context_partial(
                        self.context, partial, lse, self.q.shape[0]
                    )
                mla.accumulate_mla_context_chunk(chunk, partial, lse, prefix, plse)
        mla.merge_attn_states(
            output=self.out,
            prefix_output=prefix,
            prefix_lse=plse,
            suffix_output=suffix,
            suffix_lse=slse,
        )
        return self.out

    def verify(self):
        b, h, p, q = self.shape
        actual = self.total().clone()
        torch.testing.assert_close(actual, self.core(), atol=0.001, rtol=0.001)
        encoded = (
            (self.packed / self.scale).to(FP8) if self.quant_cache else self.packed
        )
        torch.testing.assert_close(
            self.cache.view(-1, 576).view(torch.uint8)[self.slots],
            encoded.view(torch.uint8),
            rtol=0,
            atol=0,
        )
        worst = 0.0
        for i, head in {(0, 0), (b - 1, h - 1)}:
            page_data = self.cache.view(torch.uint8)[self.table[i].long()].view(
                self.cache.dtype
            )
            past = page_data.reshape(-1, 576)[:p].double() * self.scale
            logical = torch.cat((past, self.packed[i * q : (i + 1) * q].double()))
            weight = self.project.weight.view(h, 256, 512)[head].double()
            kv = logical[:, :512] @ weight.T
            keys = torch.cat([kv[:, :128], logical[:, 512:]], 1)
            if self.low:
                keys = keys.bfloat16().to(FP8).double()
                kv = kv.bfloat16().to(FP8).double()
            for t in {0, q // 2, q - 1}:
                n = p + t + 1
                query = self.prepared_q[i * q + t, head].double()
                ref = (keys[:n] @ query * 192**-0.5).softmax(0) @ kv[:n, 128:]
                obs = actual[i * q + t, head].double()
                torch.testing.assert_close(
                    obs,
                    ref,
                    rtol=0.065 if self.low else 0.025,
                    atol=0.025 if self.low else 0.009,
                )
                worst = max(worst, (ref - obs).abs().max().item())
        return worst

    def plan(self):
        return [
            dict(
                first=c.request_slice.start,
                starts=c.starts.tolist(),
                lengths=c.seq_lens.tolist(),
            )
            for c in (self.context.chunks if self.context else ())
        ]
