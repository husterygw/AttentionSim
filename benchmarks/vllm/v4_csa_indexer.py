"""Prepared FP8 CSA decode indexer using the installed vLLM operator."""

from contextlib import contextmanager
from math import ceil

import torch

from benchmarks.vllm.dsa_indexer import environment
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.model_executor.layers.sparse_attn_indexer import sparse_attn_indexer
from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata
from vllm.v1.attention.backends.mla.indexer import DeepSeekV32IndexerDecodeMetadata, DeepseekV32IndexerMetadata

TOPK, PAGE, KEY = 512, 64, 132
CAPACITY = 262144


class Case:
    def __init__(self, cfg, past, stride, seed, capacity=CAPACITY):
        torch.manual_seed(seed)
        self.cfg, self.past, self.capacity = cfg, past, capacity
        self.lengths = [(n + 1) // 4 for n in past]
        b = len(past)
        pages = [max(1, ceil(n / PAGE)) for n in self.lengths]
        nblocks = sum(pages)
        self.table = torch.zeros((b, max(pages)), device="cuda", dtype=torch.int32)
        order = torch.randperm(nblocks, device="cuda", dtype=torch.int32)
        offset = 0
        for i, num in enumerate(pages):
            self.table[i, :num] = order[offset:offset + num]
            offset += num
        rows = torch.empty((nblocks, stride), device="cuda", dtype=torch.uint8)[:, :PAGE * KEY]
        self.cache = rows.view(nblocks, PAGE, KEY)
        for chunk in rows.split(1024):
            x = torch.randn((len(chunk), 8192), device="cuda", dtype=torch.bfloat16)
            chunk[:, :8192].copy_(x.to(torch.float8_e4m3fn).view(torch.uint8))
            scales = 2.0 ** torch.randint(-1, 2, (len(chunk), PAGE), device="cuda", dtype=torch.float32)
            chunk[:, 8192:].copy_(scales.view(torch.uint8))
        self.q = torch.randn((b, 64, 128), device="cuda").to(torch.float8_e4m3fn)
        self.weights = torch.randn((b, 64), device="cuda") / (64 * 128) ** .5
        visible = torch.tensor(past, device="cuda", dtype=torch.int32) + 1
        self.lens = (visible // 4).reshape(-1, 1)
        self.schedule = get_paged_mqa_logits_metadata(self.lens, PAGE, torch.cuda.get_device_properties(0).multi_processor_count)
        slots = torch.full((b,), -1, device="cuda", dtype=torch.int64)
        decode = DeepSeekV32IndexerDecodeMetadata(self.table, self.lens, torch.ones_like(slots, dtype=torch.int32),
                                                  False, self.schedule)
        self.meta = DeepseekV32IndexerMetadata(visible, max(past) + 1, slots, b, b, 0, 0, decode)
        self.out = torch.empty((b, TOPK), device="cuda", dtype=torch.int32)
        self.hidden = torch.empty((b, 1), device="cuda", dtype=torch.bfloat16)
        self.select = get_indexer_topk(cfg.kernel_config.sparse_indexer_topk_backend)

    @contextmanager
    def context(self):
        with set_forward_context({"index_cache": self.meta}, self.cfg, num_tokens=len(self.past),
                                 slot_mapping={"index_cache": self.meta.slot_mapping}):
            yield

    def scan(self):
        return fp8_fp4_paged_mqa_logits((self.q[:, None], None), self.cache.unsqueeze(2), self.weights, self.lens,
                                       self.table, self.schedule, self.capacity, False)

    def run(self):
        return sparse_attn_indexer(self.hidden, "index_cache", self.cache, self.q, None, None, self.weights,
                                   128, "ue8m0", TOPK, 128, self.capacity, 0, self.out, True, False, False, "",
                                   topk_backend=self.cfg.kernel_config.sparse_indexer_topk_backend)

    def verify(self):
        ids = self.run()
        counts = (ids >= 0).sum(1).tolist()
        if counts != [min(n, TOPK) for n in self.lengths]:
            raise ValueError("native selection length differs from committed candidates")
        prefix = torch.arange(TOPK, device="cuda")[None, :] < self.lens
        if not bool(torch.all(torch.where(prefix, (ids >= 0) & (ids < self.lens), ids == -1))):
            raise ValueError("native local IDs are out of range or lack -1 padding")
        ordered = ids.sort(dim=1).values
        if bool(torch.any((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1]))):
            raise ValueError("native selector returned duplicate IDs")
        scores = self.scan()
        peak = 0.
        rows = sorted({0, len(self.past) // 2, len(self.past) - 1})
        for i in rows:
            n = self.lengths[i]
            if n == 0:
                continue
            pages = self.cache[self.table[i, :ceil(n / PAGE)].long()].reshape(-1, PAGE * KEY)
            k = pages[:, :8192].contiguous().view(torch.float8_e4m3fn).reshape(-1, 128)[:n].float().double()
            scales = pages[:, 8192:].contiguous().view(torch.float32).flatten()[:n].double()
            q = self.q[i].float().double()
            expected = ((k @ q.T).relu() @ self.weights[i].double()) * scales
            actual = scores[i, :n].double()
            torch.testing.assert_close(actual, expected, atol=.0003, rtol=.0003)
            picked = ids[i, :counts[i]].long()
            torch.testing.assert_close(actual[picked].sort().values, actual.topk(counts[i]).values.flip(0))
            peak = max(peak, (expected - actual).abs().max().item())
        return dict(counts=counts, checked_rows=len(rows), score_max_abs=peak)
