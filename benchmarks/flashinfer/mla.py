"""Measure the installed vLLM FLASHINFER_MLA prepared-input core."""

from math import ceil
from types import SimpleNamespace
import torch


def samples(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            fn()
    for _ in range(3):
        graph.replay()
    values = []
    for _ in range(7):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        values.append(start.elapsed_time(stop) * 1000 / 8)
    return values


def operator(b, h, k, *, prepared=None):
    from vllm.v1.attention.backends.mla import flashinfer_mla as backend

    pages = ceil(k / 64)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    if prepared is None:
        q = torch.randn(b, h, 576, **opts)
        cache = torch.randn(b * pages, 64, 576, **opts)
        table = torch.randperm(b * pages, device="cuda", dtype=torch.int32).view(
            b, pages
        )
    else:
        q, cache, table = prepared
    if pages % 2:
        table = torch.nn.functional.pad(table, (0, 1))
    lens = torch.full((b,), k, device="cuda", dtype=torch.int32)
    decode = SimpleNamespace(block_table=table, seq_lens=lens, max_query_len=1)
    meta = SimpleNamespace(
        decode=decode, causal=True, num_decodes=b, num_decode_tokens=b, max_seq_len=k
    )
    state = SimpleNamespace(
        dcp_world_size=1,
        bmm1_scale=None,
        bmm2_scale=None,
        scale=192**-0.5,
        kv_cache_dtype="auto",
        need_to_return_lse_for_decode=False,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        _mla_counter_bytes=None,
        _mla_counter_max_batch=b,
    )

    def run():
        return backend.FlashInferMLAImpl.forward_mqa(state, q, cache, meta, None)[0]

    def verify(output):
        # Check distinct requests and heads independently, including the last valid KV.
        for bi in sorted({0, b - 1}):
            for hi in sorted({0, h - 1}):
                logits, values = [], []
                # Bounded GPU memory; stable FP64 partials merged across chunks below.
                for pos in range(0, pages, 128):
                    c = cache[table[bi, pos : min(pos + 128, pages)].long()].reshape(
                        -1, 576
                    )
                    c = c[: min(len(c), k - pos * 64)].double()
                    s = c @ q[bi, hi].double() * 192**-0.5
                    logits.append(s.logsumexp(0))
                    values.append(s.softmax(0) @ c[:, :512])
                ref = torch.stack(logits).softmax(0) @ torch.stack(values)
                torch.testing.assert_close(
                    output[bi, hi].float(), ref.float(), rtol=0.025, atol=0.009
                )

    return run, verify, backend._select_mla_decode_backend(h) or "auto"
