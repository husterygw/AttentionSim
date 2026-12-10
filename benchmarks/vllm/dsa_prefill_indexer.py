"""Prepared V3.2 prefill indexer and the production main/index metadata builders."""

import importlib
from contextlib import ExitStack
from functools import partial
from math import ceil
from unittest.mock import patch

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import set_forward_context
from vllm.v1.attention.backend import CommonAttentionMetadata

from benchmarks.vllm import dsa_module as module

ix = importlib.import_module("vllm.model_executor.layers.sparse_attn_indexer")


class Runner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.op = op = module.layer(cfg, token_capacity=8192)
        dev = torch.device("cuda")
        self.main = op.attn_backend.get_builder_cls()(
            op.get_kv_cache_spec(cfg), [op.layer_name], cfg, dev
        )
        cache = op.indexer.k_cache
        self.index = cache.get_attn_backend().get_builder_cls()(
            cache.get_kv_cache_spec(cfg),
            [cache.prefix],
            cfg,
            dev,
            block_table_width=1024,
        )


class Case:
    def __init__(self, runner, b, n, seed):
        self.op = op = runner.op
        self.cfg = runner.cfg
        self.b, self.n = b, n
        torch.manual_seed(seed)
        self.table = torch.randperm(
            b * ceil(n / 64), device="cuda", dtype=torch.int32
        ).reshape(b, -1)
        self.pos = torch.arange(n, device="cuda").repeat(b)
        self.slots = (
            self.table[:, torch.arange(n, device="cuda") // 64].long() * 64
            + self.pos.view(b, n) % 64
        ).flatten()
        starts = torch.arange(b + 1, dtype=torch.int32) * n
        lengths = torch.full((b,), n, dtype=torch.int32)
        common = CommonAttentionMetadata(
            query_start_loc=starts.cuda(),
            query_start_loc_cpu=starts,
            seq_lens=lengths.cuda(),
            seq_lens_cpu_upper_bound=lengths,
            num_reqs=b,
            num_actual_tokens=b * n,
            max_query_len=n,
            max_seq_len=n,
            block_table_tensor=self.table,
            slot_mapping=self.slots,
            is_prefilling=torch.ones(b, dtype=torch.bool),
        )
        self.main = runner.main.build(0, common)
        self.index = runner.index.build(0, common)
        self.x = torch.randn(b * n, 7168, **module.OPTS)
        self.cache = torch.empty(
            self.table.numel(), 64, 132, dtype=torch.uint8, device="cuda"
        )
        self.out = op.topk_indices_buffer[: b * n]
        op.indexer.k_cache.bind_kv_cache(self.cache.unsqueeze(1))
        op.bind_kv_cache(torch.empty(self.table.numel(), 1, 64, 576, **module.OPTS))
        self.main_route = (
            ("dense_mha" if self.main.prefill.use_dense_mha else "masked_mha")
            if op._use_sparse_mha(self.main)
            else "sparse_mqa"
        )

    def context(self, mode):
        op = self.op
        return set_forward_context(
            {op.layer_name: self.main, op.indexer.k_cache.prefix: self.index},
            self.cfg,
            num_tokens=self.b * self.n,
            cudagraph_runtime_mode=CUDAGraphMode.FULL
            if mode == "full"
            else CUDAGraphMode.NONE,
            slot_mapping={
                k: self.slots for k in (op.layer_name, op.indexer.k_cache.prefix)
            },
        )

    def forward(self):
        return self.op(self.pos, self.x)

    def prepared(self):
        """Keep the actual index Q, cache and scales produced by a full uninstrumented kernel path."""
        calls = []

        def record(*a, **kw):
            calls.append(partial(ix.sparse_attn_indexer, *a, **kw))
            return ix.sparse_attn_indexer(*a, **kw)

        with patch.object(module.native, "sparse_attn_indexer", record):
            self.forward()
        (self.run,) = calls
        return self.run

    def stages(self):
        calls = []

        def hook(obj, name, stage):
            fn = getattr(obj, name)

            def wrapped(*a, **kw):
                calls.append((stage, partial(fn, *a, **kw)))
                return fn(*a, **kw)

            stack.enter_context(patch.object(obj, name, wrapped))

        with ExitStack() as stack:
            hook(ix.ops, "cp_gather_indexer_k_quant_cache", "gather")
            hook(ix, "fp8_fp4_mqa_logits", "scan")
            hook(ix.ops, "top_k_per_row_prefill", "topk")
            self.run()
        return calls

    def verify(self, calls):
        """Check request-local causal indices, sentinels and independent reference scores."""
        if not calls:
            self.out.fill_(-7)
            self.run()
            if not (self.out == -7).all().item():
                raise ValueError("skipped indexer modified the output")
            return {"rows": 0, "score_rows": 0}
        self.out.fill_(-1)
        self.run()
        q, w = self.run.args[3], self.run.args[6]
        flat = self.cache.view(-1, 8448)
        valid_count = self.pos.add(1).clamp_max(2048)
        if not torch.equal((self.out >= 0).sum(1), valid_count):
            raise ValueError("wrong Top-K row count")
        # Validate all rows in bounded blocks, including invalid sentinel and duplicate ID checks.
        for off in range(0, self.b * self.n, 256):
            out = self.out[off : off + 256]
            if (out < -1).any() or (out > self.pos[off : off + 256, None]).any():
                raise ValueError("non-causal or illegal selection")
            ordered = out.sort(dim=1).values
            if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any():
                raise ValueError("duplicate Top-K IDs")
        topk_calls = [fn for s, fn in calls if s == "topk"]
        chunks = list(zip(self.index.prefill.chunks, topk_calls, strict=True))
        worst = 0.0
        checked = 0
        for i in range(self.b) if self.b * self.n <= 128 else sorted({0, self.b - 1}):
            blocks = flat[self.table[i].long()]
            keys = (
                blocks[:, :8192]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .reshape(-1, 128)[: self.n]
                .double()
            )
            scales = (
                blocks[:, 8192:]
                .contiguous()
                .view(torch.float32)
                .reshape(-1)[: self.n]
                .double()
            )
            positions = (
                range(self.n)
                if self.b * self.n <= 128
                else sorted(
                    {
                        0,
                        self.n // 2,
                        self.n - 1,
                        min(self.n - 1, 2047),
                        min(self.n - 1, 2048),
                    }
                )
            )
            for t in positions:
                row = i * self.n + t
                ids = self.out[row]
                valid = ids[ids >= 0].long()
                scores = (
                    (keys[: t + 1] @ q[row].double().T).clamp_min(0) @ w[row].double()
                ) * scales[: t + 1]
                ch, select = next(
                    (ch, fn)
                    for ch, fn in chunks
                    if ch.token_start <= row < ch.token_end
                )
                idx = row - ch.token_start
                logits, starts, ends = select.args[:3]
                actual = logits[idx, starts[idx].item() : ends[idx].item()].double()
                torch.testing.assert_close(actual, scores, rtol=3e-4, atol=3e-4)
                worst = max(worst, (actual - scores).abs().max().item())
                if t + 1 <= 2048:
                    assert torch.equal(
                        valid.sort().values, torch.arange(t + 1, device="cuda")
                    )
                else:
                    cutoff = scores.topk(2048).values[-1]
                    if (
                        scores[valid].min() < cutoff - 1e-5
                        or not torch.isin(
                            torch.nonzero(scores > cutoff + 1e-5).flatten(), valid
                        ).all()
                    ):
                        raise ValueError(("incorrect Top-K", i, t))
                checked += 1
        return {"rows": self.b * self.n, "score_rows": checked, "max_score_abs": worst}


def eager_samples(fn):
    # Prequeue a delay before the start event to exclude Python submission gaps.
    fn()
    times = []
    for _ in range(7):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda._sleep(12_000_000)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000)
    return times
