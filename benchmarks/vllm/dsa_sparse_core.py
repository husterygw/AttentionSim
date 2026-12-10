"""Native B200 sparse MLA decode with prepared absorbed Q and fixed logical IDs."""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from vllm.v1.attention.selector import get_attn_backend

from benchmarks.flashinfer.mla_gated import runtime


@triton.jit
def _gather(
    cache, ids, out, stride: tl.constexpr, count: tl.constexpr, total: tl.constexpr
):
    # One output scalar per row keeps all 576 BF16 loads live without a KV-sized write.
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    col = tl.arange(0, 1024)
    slot = tl.load(ids + (row // count) * stride + row % count, row < total, -1)
    data = tl.load(
        cache + slot[:, None].to(tl.int64) * 576 + col[None, :],
        (slot[:, None] >= 0) & (col[None, :] < 576),
        0,
    )
    tl.store(out + row, tl.sum(data.to(tl.float32), 1), row < total)


class Case:
    def __init__(self, cfg, heads, table, rows, seed):
        b = len(rows)
        self.b, self.h, self.count = b, heads, len(rows[0])
        self.table = torch.as_tensor(table, device="cuda", dtype=torch.int32)
        self.logical = torch.full((b, 2048), -1, dtype=torch.int32, device="cuda")
        self.logical[:, : self.count] = torch.as_tensor(
            rows, device="cuda", dtype=torch.int32
        )
        torch.manual_seed(seed)
        opts = dict(device="cuda", dtype=torch.bfloat16)
        self.q = torch.randn(b, heads, 576, **opts)
        storage = torch.randn(self.table.numel(), 64, 576, **opts)
        self.cache = torch.empty_like(storage)
        self.cache.index_copy_(0, self.table.flatten().long(), storage)
        self.meta = SimpleNamespace(
            block_size=64,
            req_id_per_token=torch.arange(b, device="cuda", dtype=torch.int32),
            block_table=self.table,
            num_actual_tokens=b,
            num_decode_tokens=b,
            num_decodes=b,
        )
        cfg.model_config.hf_text_config.index_topk = 2048
        backend = get_attn_backend(
            576, torch.bfloat16, "auto", use_mla=True, use_sparse=True, num_heads=heads
        )
        self.backend = backend.get_name()
        self.impl = backend.get_impl_cls()(
            heads,
            576,
            192**-0.5,
            1,
            None,
            None,
            "auto",
            None,
            "decoder",
            None,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            qk_head_dim=192,
            v_head_dim=128,
            kv_b_proj=None,
            indexer=SimpleNamespace(topk_indices_buffer=self.logical),
        )
        self.impl.dcp_world_size = 1
        self.impl.prepare_for_batch(self.meta)
        self.physical, self.counts = self.convert()
        self.checksum = torch.empty(b * self.count, device="cuda", dtype=torch.float32)
        self.layer = SimpleNamespace()
        self.run()

    def convert(self):
        self.impl.record_logical_topk_ready()
        return self.impl._convert_logical_to_physical_topk(
            self.logical, self.meta, block_stride_rows=64, return_valid_counts=True
        )

    def gather(self):
        _gather[(triton.cdiv(self.b * self.count, 4),)](
            self.cache,
            self.physical,
            self.checksum,
            self.physical.stride(0),
            self.count,
            self.b * self.count,
        )

    def fused(self):
        if self.backend == "FLASHMLA_SPARSE":
            return self.impl._bf16_flash_mla_kernel(
                self.q, self.cache, self.physical, self.counts, self.h
            )[0]
        return self.impl._run_mqa_kernel(
            self.q, self.cache, self.physical, self.counts
        )[0]

    def run(self):
        self.impl.record_logical_topk_ready()
        return self.impl.forward_mqa(self.q, self.cache, self.meta, self.layer)[0]

    def verify(self):
        output = self.run().clone()
        slots, counts = self.convert()
        assert (counts == self.count).all().item()
        ids = self.logical[:, : self.count].long()
        expected = self.table.gather(1, ids // 64) * 64 + ids % 64
        torch.testing.assert_close(
            slots[:, : self.count].long(), expected, rtol=0, atol=0
        )
        assert (slots[:, self.count :] == -1).all().item()
        self.gather()
        worst = 0.0
        for i in sorted({0, self.b - 1}):
            kv = self.cache.view(-1, 576)[expected[i]].double()
            torch.testing.assert_close(
                self.checksum.view(self.b, -1)[i].double(),
                kv.sum(-1),
                rtol=1e-5,
                atol=3e-5,
            )
            ref = (self.q[i].double() @ kv.T * 192**-0.5).softmax(-1) @ kv[:, :512]
            torch.testing.assert_close(output[i].double(), ref, rtol=0.035, atol=0.010)
            worst = max(worst, (output[i].double() - ref).abs().max().item())
        return worst
