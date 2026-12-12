"""Native post-projection V4.0 compressor fixture with the worker's bound pages."""

from types import SimpleNamespace

import torch

from vllm.models.deepseek_v4.common.ops.fused_compress_quant_cache import compress_norm_rope_store_triton
from vllm.models.deepseek_v4.compressor import _SAVE_PARTIAL_STATES_KERNEL
from vllm.models.deepseek_v4.nvidia.ops.sparse_attn_compress_cutedsl import _SPARSE_ATTN_COMPRESSOR_CUTEDSL_KERNEL


class Case:
    def __init__(self, route, past, layout, seed, *, target=None, page_table=None):
        torch.manual_seed(seed)
        self.route, self.past = route, past
        self.ratio = r = 128 if route == "hca_main" else 4
        self.head = head = 128 if route == "csa_index" else 512
        self.page_entries = entries = 256 // r
        self.data_bytes, self.scale_bytes = (128, 4) if head == 128 else (576, 8)
        self.state_block, columns = layout["state"]["shape"]
        width = columns // 2
        b = len(past)
        state_block = self.state_block
        spans = [(max(0, p + 1 - 2*r) // state_block, p // state_block + 1) for p in past]
        table = torch.full((b, max(hi for _, hi in spans)), -1, dtype=torch.int32, device="cuda")
        order = torch.randperm(sum(hi-lo for lo, hi in spans), dtype=torch.int32, device="cuda")
        offset = 0
        for row, (lo, hi) in enumerate(spans):
            table[row, lo:hi] = order[offset:offset+hi-lo]
            offset += hi-lo
        state_rows = torch.empty((len(order), layout["state"]["strides"][0]), dtype=torch.float32, device="cuda")
        state = state_rows[:, :state_block*columns].view(-1, state_block, columns)
        state.normal_(0., .2)
        pos = torch.tensor(past, dtype=torch.int64, device="cuda")
        req = torch.arange(b, dtype=torch.int32, device="cuda")
        state_slots = table[req.long(), pos//state_block].long() * state_block + pos % state_block
        commits = [(n + 1) % r == 0 for n in past]
        self.target = target
        if target is None:
            self.storage = torch.full((b, layout["cache"]["strides"][0]), 85, dtype=torch.uint8, device="cuda")
            target = self.storage[:, :entries*(self.data_bytes+self.scale_bytes)].view(b, entries, -1)
            dest = [i*entries + ((p+1)//r-1)%entries if commit else -1
                    for i, (p, commit) in enumerate(zip(past, commits, strict=True))]
        else:
            dest = []
            for i, (p, commit) in enumerate(zip(past, commits, strict=True)):
                entry = (p+1)//r-1
                dest.append(int(page_table[i, entry//entries]) * entries + entry%entries if commit else -1)
            self.storage = target.as_strided((target.shape[0], entries*(self.data_bytes+self.scale_bytes)),
                                             (target.stride(0), 1))
        self.dest = dest
        projection = torch.randn((b, 2*width), device="cuda", dtype=torch.float32) * .35
        kv, gate = projection.chunk(2, -1)
        ape = torch.randn((r, width), device="cuda") * .1
        angles = torch.arange(max(past)+1, device="cuda")[:, None] * torch.linspace(.0001, .02, 32, device="cuda")
        rotary = torch.cat((angles.cos(), angles.sin()), dim=-1)
        self.save_args = dict(kv=kv, score=gate, ape=ape, positions=pos, state_cache=state, slot_mapping=state_slots,
                              block_size=state_block, state_width=width, compress_ratio=r, pdl_kwargs={"launch_pdl": False})
        self.commit_args = dict(
            state_cache=state, num_actual=b, token_to_req_indices=req, positions=pos, slot_mapping=state_slots,
            block_table=table, block_size=state_block, state_width=width, cos_sin_cache=rotary, kv_cache=target,
            k_cache_metadata=SimpleNamespace(slot_mapping=torch.tensor(dest, dtype=torch.int64, device="cuda")),
            pdl_kwargs={"launch_pdl": False}, head_dim=head, rope_head_dim=64, compress_ratio=r,
            overlap=r == 4, use_fp4_cache=False,
            rms_norm_weight=torch.linspace(.8, 1.2, head, dtype=torch.bfloat16, device="cuda"), rms_norm_eps=1e-6,
            quant_block=128 if head == 128 else 64, token_stride=self.data_bytes, scale_dim=self.scale_bytes,
        )

    def save(self):
        _SAVE_PARTIAL_STATES_KERNEL(**self.save_args)

    def commit(self):
        fn = compress_norm_rope_store_triton if self.head == 128 else _SPARSE_ATTN_COMPRESSOR_CUTEDSL_KERNEL
        fn(**self.commit_args)

    def run(self):
        self.save()
        self.commit()

    def record_layout(self, slot):
        size, scales = self.data_bytes, self.scale_bytes
        page, i = divmod(slot, self.page_entries)
        offset = self.page_entries * size + i * scales
        return page, slice(i * size, (i + 1) * size), slice(offset, offset + scales)

    def dequantize(self, slot):
        page, payload, scales = self.record_layout(slot)
        packed, scale = self.storage[page, payload], self.storage[page, scales]
        if self.head == 128:
            return packed.view(torch.float8_e4m3fn).double() * scale.view(torch.float32).double()
        return torch.cat((packed[:448].view(torch.float8_e4m3fn).double()
                          * (scale[:7].double()-127).exp2().repeat_interleave(64), packed[448:].view(torch.bfloat16).double()))

    def reference(self, i):
        a, r, p = self.commit_args, self.ratio, self.past[i]
        start = max(0, p + 1 - r * (1 + (r == 4)))
        pos = torch.arange(start, p + 1, device="cuda")
        pages = a["block_table"][i, pos // self.state_block].long()
        rows = a["state_cache"][pages, pos % self.state_block].double()
        columns = torch.arange(self.head, device="cuda").expand(len(pos), -1)
        if r == 4:
            columns = columns + (pos >= p+1-r).long()[:, None] * self.head
        values = rows.gather(1, columns)
        scores = rows.gather(1, columns + a["state_width"])
        h = (values * scores.softmax(0)).sum(0)
        h = h * (h.square().mean() + a["rms_norm_eps"]).rsqrt() * a["rms_norm_weight"].double()
        cos, sin = a["cos_sin_cache"][p//r*r].double().chunk(2)
        even, odd = h[-64::2].clone(), h[-63::2].clone()
        h[-64::2], h[-63::2] = even * cos - odd * sin, even * sin + odd * cos
        return h

    def verify(self):
        s = self.save_args
        state = s["state_cache"]
        before = state.clone()
        cache_before = self.storage.clone()
        self.run()
        slots = s["slot_mapping"]
        expect_gate = s["score"] + s["ape"][s["positions"] % self.ratio]
        before[slots//self.state_block, slots%self.state_block] = torch.cat((s["kv"], expect_gate), -1)
        torch.testing.assert_close(state, before, rtol=0, atol=0)
        touched = torch.zeros_like(cache_before, dtype=torch.bool)
        errors = []
        for i, d in enumerate(self.dest):
            if d < 0:
                continue
            page, payload, scales = self.record_layout(d)
            touched[page, payload] = touched[page, scales] = True
            ref = self.reference(i)
            actual = self.dequantize(d)
            torch.testing.assert_close(actual, ref, rtol=.075, atol=.006)
            errors.append((actual-ref).abs().max().item())
        torch.testing.assert_close(self.storage[~touched], cache_before[~touched], rtol=0, atol=0)
        return dict(committed=sum(d >= 0 for d in self.dest), max_abs=max(errors, default=0.))
