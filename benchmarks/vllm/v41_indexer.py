"""Prepared operands for the native V4.1 dense FP8 decode indexer."""

from contextlib import contextmanager
from math import ceil

import torch
from vllm.forward_context import set_forward_context
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import select_candidate_blocks
from vllm.model_executor.layers.sparse_attn_indexer import sparse_attn_indexer
from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata
from vllm.v1.attention.backends.mla.indexer import DeepSeekV32IndexerDecodeMetadata, DeepseekV32IndexerMetadata

from attention_sim.paths.deepseek_v41.indexer import BLOCK, CAPACITY, HEADS, KEEP, TOPK


class Case:
    def __init__(self, cfg, spec, layout, seed):
        torch.manual_seed(seed)
        self.cfg, self.spec = cfg, spec
        self.visible = tuple(row["past_tokens"] + 1 for row in spec["requests"])
        self.ratio, self.batch = spec["compress_ratio"], len(self.visible)
        self.lengths = tuple(n // self.ratio for n in self.visible)
        self.width = CAPACITY // self.ratio
        page, key = layout["shape"]
        self.page = page
        stride = layout["strides"][0]
        pages = [max(1, ceil(n/page)) for n in self.lengths]
        self.table = torch.zeros((self.batch, max(pages)), device="cuda", dtype=torch.int32)
        order = torch.randperm(sum(pages), device="cuda", dtype=torch.int32)
        offset = 0
        for row, count in zip(self.table, pages, strict=True):
            row[:count] = order[offset:offset+count]
            offset += count
        flat = torch.empty((offset, stride), device="cuda", dtype=torch.uint8)[:, :page*key]
        for chunk in flat.split(512):
            keys = torch.randn((len(chunk), page*128), device="cuda", dtype=torch.bfloat16)
            chunk[:, :page*128].copy_(keys.to(torch.float8_e4m3fn).view(torch.uint8))
            scales = 2. ** torch.randint(-2, 2, (len(chunk), page), device="cuda", dtype=torch.float32)
            chunk[:, page*128:].copy_(scales.view(torch.uint8))
        self.cache = flat.view(offset, page, key)
        self.q = torch.randn((self.batch, HEADS, 128), device="cuda").to(torch.float8_e4m3fn)
        self.weights = torch.randn((self.batch, HEADS), device="cuda") / (HEADS*128) ** .5
        visible = torch.tensor(self.visible, device="cuda", dtype=torch.int32)
        self.lens = (visible // self.ratio).view(-1, 1)
        sm = torch.cuda.get_device_properties(0).multi_processor_count
        self.schedule = get_paged_mqa_logits_metadata(self.lens, page, sm)
        slots = torch.full((self.batch,), -1, device="cuda", dtype=torch.int64)
        decode = DeepSeekV32IndexerDecodeMetadata(self.table, self.lens, torch.ones_like(visible),
                                                  False, self.schedule)
        self.meta = DeepseekV32IndexerMetadata(visible, max(self.visible), slots, self.batch, self.batch, 0, 0, decode)
        self.out = torch.empty((self.batch, TOPK), device="cuda", dtype=torch.int32)
        self.hidden = torch.empty((self.batch, 1), device="cuda", dtype=torch.bfloat16)
        self.blocks = self.out.new_full((self.batch, KEEP), -1) if self.ratio == 1 else None
        if spec["mode"] == "reindex":
            for dst, req in zip(self.blocks, spec["requests"], strict=True):
                ids = req["candidate_blocks"]
                dst[:len(ids)] = dst.new_tensor(ids)

    @contextmanager
    def context(self):
        with set_forward_context({"index_cache": self.meta}, self.cfg, num_tokens=self.batch,
                                 slot_mapping={"index_cache": self.meta.slot_mapping}):
            yield

    def scan(self, query=None):
        q = self.q if query is None else query
        return fp8_fp4_paged_mqa_logits((q[:, None], None), self.cache.unsqueeze(2), self.weights,
                                       self.lens, self.table, self.schedule, self.width, False)

    def producer_blocks(self):
        out = torch.empty_like(self.blocks)
        q = self.q.view(torch.uint8).roll(1, dims=1).view(self.q.dtype)
        select_candidate_blocks(self.scan(q), None, self.lens.flatten(), KEEP, BLOCK, out)
        return out

    def run(self):
        return sparse_attn_indexer(
            self.hidden, "index_cache", self.cache, self.q, None, None, self.weights, 128, "ue8m0",
            TOPK, 128, self.width, 0, self.out, True, False, False, "",
            candidate_blocks=self.blocks, candidate_block_size=BLOCK if self.blocks is not None else 0,
            candidate_write=self.ratio == 1 and self.spec["mode"] == "full",
            topk_backend=self.cfg.kernel_config.sparse_indexer_topk_backend,
        )

    def verify(self):
        ids = self.run().tolist()
        scores = self.scan()
        block_rows = self.blocks.tolist() if self.blocks is not None else None
        counts, max_error = [], 0.
        audited = {0, self.batch//2, self.batch-1}
        for i, n in enumerate(self.lengths):
            got = [x for x in ids[i] if x >= 0]
            allowed = set(range(n))
            if self.spec["mode"] == "reindex":
                blocks = set(block_rows[i]) - {-1}
                allowed = {j for j in allowed if j//BLOCK in blocks}
            if (len(got) != min(len(allowed), TOPK) or len(got) != len(set(got)) or not set(got) <= allowed
                    or ids[i] != got + [-1]*(TOPK-len(got))):
                raise ValueError(f"unexpected local index selection for row {i}")
            counts.append(len(got))
            if not n or i not in audited:
                continue
            pages = self.cache[self.table[i, :ceil(n/self.page)].long()].reshape(-1, self.page*132)
            keys = pages[:, :self.page*128].contiguous().view(torch.float8_e4m3fn).reshape(-1, 128)[:n].double()
            scale = pages[:, self.page*128:].contiguous().view(torch.float32).flatten()[:n].double()
            reference = ((keys @ self.q[i].double().T).relu() @ self.weights[i].double()) * scale
            actual = scores[i, :n].double()
            torch.testing.assert_close(actual, reference, atol=.0004, rtol=.0004)
            max_error = max(max_error, (actual-reference).abs().max().item())
            if block_rows is not None and self.spec["mode"] == "full":
                block_scores = torch.nn.functional.pad(actual, (0, -n % BLOCK), value=-torch.inf)
                block_scores = block_scores.view(-1, BLOCK).amax(1)
                block_scores[-1] = torch.inf
                chosen = [j for j in block_rows[i] if j >= 0]
                if len(chosen) != min(KEEP, len(block_scores)) or len(set(chosen)) != len(chosen):
                    raise ValueError("invalid candidate block list")
                torch.testing.assert_close(block_scores[chosen].sort().values,
                                           block_scores.topk(len(chosen)).values.flip(0))
            if got:
                torch.testing.assert_close(actual[got].sort().values,
                                           actual[sorted(allowed)].topk(len(got)).values.flip(0))
        return dict(selected=ids, candidates=block_rows, counts=counts, max_score_abs_error=max_error)
