"""B200 first-prompt precision routes, starting at expanded Q/K/V and latent inputs."""

from math import ceil
from types import SimpleNamespace
import torch
from vllm.v1.attention.backends.mla.prefill import get_mla_prefill_backend
from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonMetadataBuilder,
    backend_supports_prefill_query_quantization,
)
from benchmarks.flashinfer.mla_fp8 import FP8, KS, update

MODES = ("bf16", "fp8_cache", "fp8_compute")
OPTS = dict(device="cuda", dtype=torch.bfloat16)


def tensors(n, h):
    return (
        torch.randn(n, h, 192, **OPTS),
        torch.randn(n, h, 192, **OPTS),
        torch.randn(n, h, 256, **OPTS)[..., 128:],
    )


def convert(inputs):
    return tuple(x.to(FP8) for x in inputs)


def write_inputs(b, q):
    n = b * q
    packed = torch.randn(n, 576, **OPTS)
    pages = ceil(q / 64)
    ids = torch.randperm(b * pages, device="cuda").view(b, pages)
    pos = torch.arange(q, device="cuda")
    slots = (ids[:, pos // 64] * 64 + pos % 64).flatten()
    return packed, slots


def writer(b, q, fp8, source=None):
    n = b * q
    pages = ceil(q / 64)
    packed, slots = source or write_inputs(b, q)
    latent, rope = packed.split([512, 64], -1)
    scale = torch.tensor(KS, device="cuda")
    cache = torch.empty(
        b * pages, 64, 576, device="cuda", dtype=FP8 if fp8 else torch.bfloat16
    )

    def run():
        update(latent, rope.unsqueeze(1), cache, slots, scale, fp8)

    def check():
        run()
        idx = [0, n // 2, n - 1]
        expected = (packed[idx] / KS).to(FP8) if fp8 else packed[idx]
        actual = cache.view(-1, 576).view(torch.uint8)[slots[idx]]
        if not torch.equal(actual, expected.view(torch.uint8)):
            raise ValueError("invalid latent cache write")

    return run, check


def operator(cfg, shape, mode, inputs, write):
    b, h, q = shape
    low = mode == "fp8_compute"
    cfg.cache_config.cache_dtype = "auto" if mode == "bf16" else "fp8_e4m3"
    cfg.attention_config.use_prefill_query_quantization = low
    cfg.attention_config.mla_prefill_backend = (
        MLAPrefillBackendEnum.TRTLLM_RAGGED if low else None
    )
    # vLLM normally uses one engine configuration per process.
    backend_supports_prefill_query_quantization.cache_clear()
    cls = get_mla_prefill_backend(cfg)
    dtype = MLACommonMetadataBuilder.determine_prefill_query_data_type(
        cfg, torch.bfloat16
    )
    if (cls.get_name(), dtype) != (
        ("TRTLLM_RAGGED", FP8) if low else ("FLASH_ATTN", torch.bfloat16)
    ):
        raise ValueError(f"unmodeled route {cls.get_name()}, {dtype}")
    impl = cls(h, 192**-0.5, 512, 128, 64, 128, cfg)
    starts = torch.arange(b + 1, dtype=torch.int32, device="cuda") * q
    impl.prepare_metadata(
        SimpleNamespace(
            query_start_loc=starts,
            max_query_len=q,
            query_lens_cpu=torch.full((b,), q, dtype=torch.int32),
            output_dtype=torch.bfloat16,
        )
    )
    prepared = convert(inputs) if low else inputs

    def core(args):
        return impl.run_prefill_new_tokens(
            q=args[0], k=args[1], v=args[2], return_softmax_lse=False
        )

    def prep_core():
        return core(convert(inputs) if low else inputs)

    def total():
        write()
        return prep_core()

    def check():
        out = total()
        if out.shape != (b * q, h, 128) or out.dtype != torch.bfloat16:
            raise ValueError("unexpected output")
        misses = count = 0
        peak = 0.0
        for bi, hi in {(0, 0), (b - 1, h - 1)}:
            for t in {0, min(q - 1, 127), q // 2, q - 1}:
                a = bi * q
                qq = prepared[0][a + t, hi].double()
                kk = prepared[1][a : a + t + 1, hi].double()
                vv = prepared[2][a : a + t + 1, hi].double()
                ref = (kk @ qq * 192**-0.5).softmax(0) @ vv
                result = out[a + t, hi].double()
                if not torch.isfinite(result).all():
                    raise ValueError("nonfinite prefill output")
                misses += (
                    (
                        ~torch.isclose(
                            ref,
                            result,
                            atol=0.045 if low else 0.009,
                            rtol=0.07 if low else 0.025,
                        )
                    )
                    .sum()
                    .item()
                )
                peak = max(peak, (result - ref).abs().max().item())
                count += ref.numel()
        return dict(checked=count, mismatched=misses, max_abs=peak)

    return (
        dict(core=lambda: core(prepared), prepare_core=prep_core, total=total),
        check,
        dict(
            backend=cls.get_name(),
            input_dtype=str(dtype),
            output_dtype="torch.bfloat16",
            strides=[list(x.stride()) for x in prepared],
        ),
    )
