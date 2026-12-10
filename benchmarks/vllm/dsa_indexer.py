"""Prepared-input NVIDIA DeepSeek-V3.2 decode indexer, one query per request."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from math import ceil
import numpy as np
import torch

from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.indexer_topk import get_indexer_topk
from vllm.model_executor.layers.sparse_attn_indexer import sparse_attn_indexer
from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
)

CAPACITY = 65536
TOPK = 2048


@contextmanager
def environment():
    from harness.collect.mla_parity import make_config
    from vllm.config import set_current_vllm_config
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        is_workspace_manager_initialized,
    )

    if "B200" not in torch.cuda.get_device_name():
        raise ValueError("DSA profile requires B200")
    with TemporaryDirectory() as folder:
        cfg = make_config(Path(folder), CAPACITY)
        cfg.scheduler_config.max_num_seqs = 128
        with set_current_vllm_config(cfg), torch.inference_mode():
            if not is_workspace_manager_initialized():
                init_workspace_manager(torch.device("cuda:0"))
            yield cfg


class Case:
    def __init__(self, cfg, batch, length, seed):
        torch.manual_seed(seed)
        self.cfg, self.b, self.length = cfg, batch, length
        pages = ceil(length / 64)
        nblocks = batch * pages
        self.table = torch.randperm(nblocks, device="cuda", dtype=torch.int32).reshape(
            batch, pages
        )
        self.cache = torch.empty((nblocks, 64, 132), device="cuda", dtype=torch.uint8)
        flat = self.cache.view(nblocks, -1)
        # In a physical page, all E4M3 vectors precede all FP32 per-token scales.
        for chunk in flat.split(1024):
            x = torch.randn((len(chunk), 8192), device="cuda", dtype=torch.bfloat16)
            chunk[:, :8192].copy_(x.to(torch.float8_e4m3fn).view(torch.uint8))
            scales = 2.0 ** torch.randint(
                -1, 2, (len(chunk), 64), device="cuda", dtype=torch.float32
            )
            chunk[:, 8192:].copy_(scales.view(torch.uint8))
        self.q = torch.randn((batch, 64, 128), device="cuda").to(torch.float8_e4m3fn)
        self.weights = torch.randn((batch, 64), device="cuda") / (64 * 128) ** 0.5
        self.lens = torch.full((batch, 1), length, device="cuda", dtype=torch.int32)
        self.schedule = get_paged_mqa_logits_metadata(
            self.lens, 64, torch.cuda.get_device_properties(0).multi_processor_count
        )
        slots = self.table[:, -1].long() * 64 + (length - 1) % 64
        decode = DeepSeekV32IndexerDecodeMetadata(
            self.table,
            self.lens,
            torch.ones_like(slots, dtype=torch.int32),
            False,
            self.schedule,
        )
        self.meta = DeepseekV32IndexerMetadata(
            self.lens.flatten(), length, slots, batch, batch, 0, 0, decode
        )
        self.out = torch.full((batch, TOPK), -1, device="cuda", dtype=torch.int32)
        self.hidden = torch.empty(batch, 1536, device="cuda", dtype=torch.bfloat16)
        self.select = get_indexer_topk(cfg.kernel_config.sparse_indexer_topk_backend)
        self.logits = self.scan()
        self.route = self.select.resolve_backend(self.logits, TOPK, batch)

    def context(self):
        return set_forward_context(
            {"index_cache": self.meta},
            self.cfg,
            num_tokens=self.b,
            slot_mapping={"index_cache": self.meta.slot_mapping},
        )

    def scan(self):
        return fp8_fp4_paged_mqa_logits(
            (self.q[:, None], None),
            self.cache.unsqueeze(2),
            self.weights,
            self.lens,
            self.table,
            self.schedule,
            CAPACITY,
            False,
        )

    def topk(self):
        self.select(self.logits, self.lens, 1, self.out, TOPK, self.length)

    def run(self):
        return sparse_attn_indexer(
            self.hidden,
            "index_cache",
            self.cache,
            self.q,
            None,
            None,
            self.weights,
            128,
            "ue8m0",
            TOPK,
            128,
            CAPACITY,
            0,
            self.out,
            True,
            False,
            False,
            "",
            skip_topk_buffer_clear=True,
            topk_backend=self.cfg.kernel_config.sparse_indexer_topk_backend,
        )

    def verify(self):
        indices = self.run().cpu().numpy()
        worst = 0.0
        for row in sorted({0, self.b - 1}):
            valid = indices[row][indices[row] != -1]
            assert len(valid) == min(TOPK, self.length) and len(
                np.unique(valid)
            ) == len(valid)
            assert min(valid) >= 0 and max(valid) < self.length
            physical = self.cache[self.table[row].long()].view(-1, 8448)
            keys = (
                physical[:, :8192]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .float()
                .cpu()
                .numpy()
                .reshape(-1, 128)[: self.length]
            )
            scale = (
                physical[:, 8192:]
                .contiguous()
                .view(torch.float32)
                .cpu()
                .numpy()
                .reshape(-1)[: self.length]
            )
            q = self.q[row].float().cpu().numpy()
            w = self.weights[row].cpu().numpy()
            ref = (np.maximum(keys.astype(np.float64) @ q.T, 0) @ w) * scale
            measured = self.logits[row, : self.length].cpu().numpy()
            np.testing.assert_allclose(measured, ref, atol=0.0003, rtol=0.0003)
            worst = max(worst, float(np.max(abs(measured - ref))))
            if len(valid) < self.length:
                cutoff = np.partition(measured, -TOPK)[-TOPK]
                assert np.all(measured[valid] >= cutoff)
                assert set(np.flatnonzero(measured > cutoff)).issubset(valid)
            else:
                np.testing.assert_array_equal(np.sort(valid), np.arange(self.length))
        return dict(checked_rows=len({0, self.b - 1}), score_max_abs=worst)
