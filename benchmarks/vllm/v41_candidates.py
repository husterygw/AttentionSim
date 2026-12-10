"""Native candidate block publishing and masking, starting with prepared logits."""

from math import ceil
import torch
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    select_candidate_blocks,
    apply_candidate_mask,
)


class Case:
    def __init__(self, rows, width, kept, packed):
        self.block = 64
        torch.manual_seed(278)
        # Integer permutation produces unique block maxima, including for partial rows.
        self.logits = torch.stack(
            [torch.randperm(width, device="cuda").float() for _ in range(rows)]
        )
        self.masked = self.logits.clone()
        self.starts = (
            (torch.arange(rows, device="cuda", dtype=torch.int32) * 3 % 17)
            if packed
            else None
        )
        self.ends = (
            width - torch.arange(rows, device="cuda", dtype=torch.int32) * 7 % 37
        )
        self.out = torch.empty(rows, kept, device="cuda", dtype=torch.int32)
        self.select()

    def select(self):
        select_candidate_blocks(
            self.logits, self.starts, self.ends, self.out.shape[1], self.block, self.out
        )

    def mask(self):
        apply_candidate_mask(self.masked, self.starts, self.ends, self.out, self.block)

    def verify(self):
        self.masked.copy_(self.logits)
        self.select()
        self.mask()
        for i in range(len(self.out)):
            start = int(self.starts[i]) if self.starts is not None else 0
            end = int(self.ends[i])
            scores = [
                self.logits[i, j : min(j + self.block, end)].max().item()
                for j in range(start, end, self.block)
            ]
            scores[-1] = float("inf")
            expected = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[
                : self.out.shape[1]
            ]
            assert self.out[i].tolist() == expected + [-1] * (
                self.out.shape[1] - len(expected)
            )
            wanted = torch.full_like(self.logits[i], -float("inf"))
            for block in expected:
                subset = slice(
                    start + block * self.block,
                    min(start + (block + 1) * self.block, end),
                )
                wanted[subset] = self.logits[i, subset]
            assert torch.equal(self.masked[i], wanted)
