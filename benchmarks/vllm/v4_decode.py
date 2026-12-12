"""Prepared single-token V4.0 FlashMLA decode on B200, using private paged KV."""

from math import ceil
from types import SimpleNamespace

import torch
from vllm.models.deepseek_v4.nvidia.model import _select_dsv4_attn_cls
from vllm.models.deepseek_v4.sparse_mla import build_c128a_topk_metadata
from vllm.v1.attention.ops.flashmla import get_mla_metadata


def pool(counts, offsets, block, width, stride=None):
    """Assign disjoint, shuffled physical pages; pack data then scales within each page."""
    pages = [max(1, ceil((n + o) / block)) for n, o in zip(counts, offsets)]
    num_pages = sum(pages)
    minimum = ceil((584 * block) / 576) * 576
    if stride is not None and (stride < minimum or stride % 576):
        raise ValueError("invalid packed-page stride")
    stride = minimum if stride is None else stride
    storage = torch.empty((num_pages, stride), dtype=torch.uint8, device="cuda")
    data = storage[:, : block * 576].view(num_pages, block, 576)
    scales = storage[:, block * 576 : block * 584].view(num_pages, block, 8)
    scales.zero_()
    values = (
        torch.randn((num_pages, block, 512), device="cuda", dtype=torch.bfloat16) * 0.35
    )
    scale = torch.randint(
        -1, 2, (num_pages, block, 7), device="cuda", dtype=torch.int16
    )
    scales[:, :, :7] = (scale + 127).byte()
    factors = (2.0 ** scale.float()).repeat_interleave(64, -1)
    quant = (values[:, :, :448] / factors).to(torch.float8_e4m3fn)
    data[:, :, :448] = quant.view(torch.uint8)
    data[:, :, 448:] = values[:, :, 448:].contiguous().view(torch.uint8)
    values[:, :, :448] = quant.float() * factors
    table = torch.zeros((len(counts), max(pages)), dtype=torch.int32, device="cuda")
    ids = table.new_full((len(counts), width), -1)
    order = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    pos = 0
    for i, (count, skip, size) in enumerate(zip(counts, offsets, pages)):
        table[i, :size] = order[pos : pos + size]
        x = torch.arange(skip, skip + count, device="cuda")
        ids[i, :count] = table[i, x // block] * block + x % block
        pos += size
    cache = storage.as_strided((num_pages, block, 584), (stride, 584, 1))
    return cache, ids, values.flatten(0, 1), table


class Case:
    def __init__(
        self,
        raw_counts,
        comp_counts,
        offsets,
        *,
        seed=1701,
        probe_width=None,
        past=None,
        page_strides=(None, None),
    ):
        torch.manual_seed(seed)
        b = len(raw_counts)
        self.cls = _select_dsv4_attn_cls(
            SimpleNamespace(attention_config=SimpleNamespace(backend=None))
        )
        self.backend = self.cls.backend_cls.get_name()
        if self.backend != "FLASHMLA_SPARSE_DSV4":
            raise RuntimeError(self.backend)
        self.q = torch.randn(b, 64, 512, dtype=torch.bfloat16, device="cuda")
        self.out = torch.empty_like(self.q)
        self.sink = torch.linspace(-2, 6, 64, device="cuda", dtype=torch.float32)
        cache, ids, vals, self.window_table = pool(raw_counts, offsets, 64, 128, page_strides[0])
        raw_lens = torch.tensor(raw_counts, device="cuda", dtype=torch.int32)
        self.inputs = [(ids, vals, raw_counts)]
        self.sched = get_mla_metadata()[0]
        self.swa = SimpleNamespace(
            num_decodes=b,
            num_decode_tokens=b,
            decode_swa_indices=ids[:, None, :],
            decode_swa_lens=raw_lens,
            is_valid_token=torch.ones_like(raw_lens, dtype=torch.bool),
            tile_sched_swaonly=self.sched,
            tile_sched_c128a=self.sched,
        )
        self.extra = self.meta = None
        if comp_counts is not None:
            width = probe_width or max(
                128, 1 << (max(1, max(comp_counts)) - 1).bit_length()
            )
            self.extra, expected, vals, table = pool(comp_counts, [0] * b, 2, width, page_strides[1])
            self.compressed_table = table
            counts = torch.tensor(comp_counts, device="cuda", dtype=torch.int32)
            # Primitive probes choose a position yielding the requested entry count.
            positions = (
                torch.tensor(past, device="cuda")
                if past is not None
                else ((counts.long() + 1) * 128 - 2)
            )
            ids2, lens, _ = build_c128a_topk_metadata(
                positions,
                128,
                b,
                torch.arange(b, device="cuda", dtype=torch.int32),
                table,
                2,
                torch.zeros_like(positions),
                torch.empty_like(expected),
                torch.empty_like(counts),
                torch.empty_like(expected),
                max_compressed_tokens=width,
            )
            torch.testing.assert_close(ids2, expected)
            torch.testing.assert_close(lens, counts)
            self.inputs.append((expected, vals, comp_counts))
            self.meta = SimpleNamespace(
                block_size=256,
                c128a_global_decode_topk_indices=ids2[:, None, :],
                c128a_decode_topk_lens=lens,
            )
        self.layer = SimpleNamespace(
            compress_ratio=128 if comp_counts is not None else 1,
            swa_cache_layer=SimpleNamespace(kv_cache=cache),
            scale=512**-0.5,
            attn_sink=self.sink,
        )

    def run(self):
        self.cls._forward_decode(
            self.layer,
            self.q,
            self.extra,
            self.swa,
            self.meta,
            self.extra is None,
            self.out,
        )

    def verify(self):
        self.run()
        worst = 0.0
        for i in sorted({0, len(self.q) // 2, len(self.q) - 1}):
            kv = torch.cat(
                [v[ix[i, : counts[i]].long()] for ix, v, counts in self.inputs]
            ).double()
            q = self.q[i, [0, 31, 63]].double()
            score = (q @ kv.T) * 512**-0.5
            logits = torch.cat([score, self.sink[[0, 31, 63], None].double()], dim=-1)
            expected = logits.softmax(-1)[:, :-1] @ kv
            actual = self.out[i, [0, 31, 63]].double()
            torch.testing.assert_close(actual, expected, atol=0.007, rtol=0.025)
            worst = max(worst, (actual - expected).abs().max().item())
        return worst
