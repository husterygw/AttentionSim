"""Paired vLLM MLA decode from BF16 absorbed Q parts and one new latent per request."""

from contextlib import contextmanager
from math import ceil
from types import SimpleNamespace
import torch
from vllm.model_executor.layers.attention.mla_attention import (
    _DecodeConcatQuantFP8,
    GroupShape,
)
from vllm.v1.attention.backends.mla.flashinfer_mla import FlashInferMLAImpl
from vllm.v1.attention.selector import get_attn_backend

QS, KS = 0.125, 0.25
FP8 = torch.float8_e4m3fn


@contextmanager
def environment():
    from benchmarks.flashinfer.mla_prefill import environment as vllm_environment

    # This harness exercises many independent engine shapes in one process.
    # Warm each shape before graph capture, including singleton-specialized graphs.
    with (
        torch._dynamo.config.patch(
            recompile_limit=256, accumulated_recompile_limit=512
        ),
        vllm_environment(),
    ):
        yield


def quantizer():
    return _DecodeConcatQuantFP8(
        static=True, group_shape=GroupShape.PER_TENSOR, compile_native=True
    )


def operands(b, h):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    return torch.randn(b, h, 512, **opts), torch.randn(b, h, 192, **opts)[..., 128:]


def prepare(parts, quant, scale, fp8):
    return quant(*parts, scale) if fp8 else torch.cat(parts, -1)


def update(latent, rope, cache, slots, scale, fp8):
    FlashInferMLAImpl.do_kv_cache_update(
        None, latent, rope, cache, slots, "fp8_e4m3" if fp8 else "auto", scale
    )


def paired(b, h, k, quant, *, page_size=64, capture_max_length=None, precisions=(False, True), scratch_write=False):
    pages = ceil(k / page_size)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    parts = operands(b, h)
    table = torch.randperm(b * pages, device="cuda", dtype=torch.int32).reshape(
        b, pages
    )
    cap_pages = ceil((capture_max_length or k) / 128) * (128 // page_size)
    table = torch.nn.functional.pad(table, (0, cap_pages - pages))
    slots = table[:, pages - 1].long() * page_size + (k - 1) % page_size
    latent = torch.randn(b, 512, **opts)
    rope = torch.randn(b, 1, 64, **opts)
    cache = torch.randn(b * pages, page_size, 576, **opts)
    cache8 = None
    if True in precisions:
        cache8 = torch.empty_like(cache, dtype=FP8)
        for dst, src in zip(cache8.split(256), cache.split(256)):
            dst.copy_(src / KS)
    qscale = torch.tensor(QS, device="cuda")
    kscale = torch.tensor(KS, device="cuda")
    decode = SimpleNamespace(
        block_table=table,
        seq_lens=torch.full((b,), k, device="cuda", dtype=torch.int32),
        max_query_len=1,
    )
    meta = SimpleNamespace(
        causal=True, decode=decode, num_decodes=b, num_decode_tokens=b, max_seq_len=capture_max_length or k
    )
    layer = SimpleNamespace(_q_scale_float=QS, _k_scale_float=KS)

    def make(fp8):
        dtype = "fp8_e4m3" if fp8 else "auto"
        selected = get_attn_backend(
            576, torch.bfloat16, dtype, use_mla=True, num_heads=h
        )
        if selected.get_name() != "FLASHINFER_MLA":
            raise ValueError(f"unmodeled backend {selected.get_name()}")
        state = SimpleNamespace(
            dcp_world_size=1,
            bmm1_scale=None,
            bmm2_scale=None,
            scale=192**-0.5,
            kv_cache_dtype=dtype,
            need_to_return_lse_for_decode=False,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            _mla_counter_bytes=None,
            _mla_counter_max_batch=b,
        )
        storage = cache8 if fp8 else cache

        def write():
            update(latent, rope, storage, slots, kscale, fp8)

        if scratch_write:
            scratch = torch.empty_like(storage)

            def write_scratch():
                update(latent, rope, scratch, slots, kscale, fp8)

        def prep():
            return prepare(parts, quant, qscale, fp8)

        write()
        q = prep()

        def core(query):
            return FlashInferMLAImpl.forward_mqa(state, query, storage, meta, layer)[0]

        def total():
            write()
            return core(prep())

        def verify():
            expected = torch.cat(parts, -1)
            token = torch.cat((latent, rope.squeeze(1)), -1)
            if fp8:
                expected = (expected / QS).to(FP8)
                token = (token / KS).to(FP8)
            assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))
            written = storage.view(-1, 576).view(torch.uint8)[slots].view(storage.dtype)
            assert torch.equal(written.view(torch.uint8), token.view(torch.uint8))
            out = total()
            assert out.dtype == torch.bfloat16 and out.shape == (b, h, 512)
            err = 0.0
            mismatched = 0
            checked = 0
            for i, j in {(0, 0), (b - 1, h - 1)}:
                kv = (
                    storage.view(torch.uint8)[table[i, :pages].long()]
                    .view(storage.dtype)
                    .flatten(0, 1)[:k]
                    .double()
                )
                query = q[i, j].double()
                if fp8:
                    kv *= KS
                    query *= QS
                ref = (kv @ query * 192**-0.5).softmax(0) @ kv[:, :512]
                err = max(err, (out[i, j] - ref).abs().max().item())
                if not torch.isfinite(out[i, j]).all():
                    raise ValueError("non-finite MLA output")
                matched = torch.isclose(
                    out[i, j].double(),
                    ref,
                    rtol=0.07 if fp8 else 0.025,
                    atol=0.045 if fp8 else 0.009,
                )
                mismatched += (~matched).sum().item()
                checked += matched.numel()
            return dict(
                max_abs_reference_error=err,
                mismatched_elements=mismatched,
                checked_elements=checked,
                within_reference_tolerance=(mismatched == 0),
            )

        ops = dict(
            core=lambda: core(q),
            q_prepare=prep,
            kv_update=write,
            q_core=lambda: core(prep()),
            total=total,
        )
        if scratch_write:
            ops.update(kv_update_scratch=write_scratch, page_table=table[:, :pages].tolist(), slots=slots.tolist())
        return ops, verify

    return tuple(make(fp8) for fp8 in precisions)
