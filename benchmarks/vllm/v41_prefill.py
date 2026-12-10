"""Execute the V4.1 MXFP8/NVFP4 prefill including the paged cache gathers."""

from types import SimpleNamespace
import torch
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from benchmarks.vllm.v4_prefill import Case as Geometry
from benchmarks.vllm.v41_decode import packed


class Case(Geometry):
    def __init__(self, ratio, requests, width):
        super().__init__("swa", requests)
        self.r = ratio
        self.layer.compress_ratio = ratio
        lens = [p + q for p, q in requests]
        self.window, self.raw_vals, self.raw_table = packed(lens, 64, False)
        self.swa.block_table = self.raw_table
        if ratio:
            block = 256 // ratio
            self.extra, self.vals, self.table = packed(
                [n // ratio for n in lens], block, True
            )
            self.meta = SimpleNamespace(block_size=256, block_table=self.table)
            self.entries = torch.full(
                (self.q.size(0), width), -1, dtype=torch.int32, device="cuda"
            )
            j = 0
            for p, q in requests:
                for t in range(p, p + q):
                    ids = torch.randperm((t + 1) // ratio, device="cuda")[:width]
                    self.entries[j, : len(ids)] = ids
                    j += 1
            self.layer.topk_indices_buffer = self.entries

    def run(self):
        DeepseekV4FlashMLAAttention._forward_prefill(
            self.layer,
            self.q,
            self.pos,
            self.extra,
            self.window,
            self.out,
            self.meta,
            self.swa,
        )
