"""Worker-layout V4.1 decode fixture calling the SM100 MegaAttention operator."""

import torch

from attention_sim.paths.deepseek_v41.decode import DIM, HEADS, TOPK, WINDOW, physical_rows
from benchmarks.vllm.v41_decode import packed
from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens
from vllm.models.deepseek_v41.common.ops.fused_layout import permute_q_to_fused
from vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn import _ROPE_ARGS, _SF_ARGS, alloc_mega_attn_output


def bound_pool(rows, layout, *, fp4):
    block, width = layout["shape"]
    stride = layout["strides"][0]
    pages = sorted({slot // block for row in rows for slot in row}) or [0]
    pages_gpu = torch.tensor(pages, device="cuda", dtype=torch.long)
    compact, values, _ = packed([len(pages)*block], block, fp4)
    # Every referenced page is populated. Use its actual worker stride and
    # physical ID even when the intervening pages are unreferenced.
    pool = torch.empty((pages[-1]+1, stride), dtype=torch.uint8, device="cuda")[:, :block*width]
    pool.index_copy_(0, pages_gpu, compact.flatten(1))
    return pool.view(-1, block, width).unsqueeze(-2), values, {p: i for i, p in enumerate(pages)}


class Case:
    def __init__(self, case, layouts, seed=25741, *, alternate=None):
        torch.manual_seed(seed)
        self.case = case
        b, m = len(case.past), case.graph_batch
        self.query = torch.randn((m, HEADS, DIM), dtype=torch.bfloat16, device="cuda") * .35
        self.q = permute_q_to_fused(self.query)
        self.pos = torch.tensor(case.past + (0,) * (m-b), device="cuda", dtype=torch.int32)
        span = torch.arange(max(case.past)+1, device="cuda", dtype=torch.float32)
        inverse = 160000. ** (-torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64)
        phase = span[:, None]*inverse[None]
        self.rope = torch.cat((phase.cos(), phase.sin()), 1)
        self.sink = torch.linspace(-2, 4, HEADS, device="cuda")
        self.out = alloc_mega_attn_output(m, 8, torch.device("cuda"))
        raw, extra = physical_rows(case)
        self.expected = (raw, extra)
        self.raw_pool, values, remap = bound_pool(raw, layouts["swa"], fp4=False)
        self.reference_pools = [(raw, values, remap, layouts["swa"]["shape"][0])]
        self.raw_ids, self.raw_lens = self.indices(raw, m, WINDOW)
        self.extra_pool = None
        if case.ratio:
            block, _ = layouts["compressed"]["shape"]
            union = extra if alternate is None else extra + physical_rows(alternate)[1]
            self.extra_pool, values, remap = bound_pool(union, layouts["compressed"], fp4=True)
            self.reference_pools.append((extra, values, remap, block))
            local, _ = self.indices(case.selected, m, TOPK)
            table = local.new_zeros((m, max(1, max(map(len, case.compressed_pages)))))
            for i, row in enumerate(case.compressed_pages):
                table[i, :len(row)] = local.new_tensor(row)
            requests = torch.arange(m, device="cuda", dtype=torch.int32)
            is_valid = requests < b
            self.mapping = (local, requests, table, block, is_valid)

    def select(self, case):
        old = self.case
        if (old.ratio, old.past, old.graph_batch, old.swa_pages, old.compressed_pages) != (
                case.ratio, case.past, case.graph_batch, case.swa_pages, case.compressed_pages):
            raise ValueError("the fixture only supports changing selected IDs or cache residency")
        if old.selected != case.selected:
            local, _ = self.indices(case.selected, case.graph_batch, TOPK)
            self.mapping[0].copy_(local)
            _, extra = physical_rows(case)
            self.expected = (self.expected[0], extra)
            _, values, remap, block = self.reference_pools[-1]
            self.reference_pools[-1] = (extra, values, remap, block)
        self.case = case

    @staticmethod
    def indices(rows, m, width):
        indices = torch.full((m, width), -1, device="cuda", dtype=torch.int32)
        for i, row in enumerate(rows):
            indices[i, :len(row)] = indices.new_tensor(row)
        lengths = indices.new_tensor([len(x) for x in rows] + [0] * (m-len(rows)))
        return indices, lengths

    def run(self):
        extra_idx, extra_lens = compute_global_topk_indices_and_lens(*self.mapping) if self.case.ratio else (None, None)
        torch.ops._flashmla_C.fused_norm_rope_attn_rope_cast_decode(
            self.q, self.raw_pool, self.raw_ids, DIM**-.5, DIM,
            self.sink, self.raw_lens, self.extra_pool, extra_idx, extra_lens, False, 0.,
            self.pos, *_ROPE_ARGS, self.rope, 8, *_SF_ARGS, self.out.data, self.out.scale)

    def rotate(self, values, pos, inverse=False):
        cos, sin = self.rope[pos].double().chunk(2)
        if inverse:
            sin = -sin
        even, odd = values[:, -64::2].clone(), values[:, -63::2].clone()
        values[:, -64::2] = even*cos - odd*sin
        values[:, -63::2] = odd*cos + even*sin
        return values

    def verify(self):
        self.run()
        b = len(self.case.past)
        if self.case.ratio:
            ids, lengths = compute_global_topk_indices_and_lens(*self.mapping)
            want, count = self.indices(self.expected[1], self.case.graph_batch, TOPK)
            torch.testing.assert_close(lengths, count)
            torch.testing.assert_close(ids[:b], want[:b])
        m = self.case.graph_batch
        packed_sf = self.out.scale.contiguous().view(torch.uint8).view(m, 8, DIM//4)
        scales = (packed_sf.float()-127).exp2().repeat_interleave(32, dim=-1)
        out = (self.out.data.float()*scales).view(m, 8, DIM//32, 8, 32).transpose(2, 3).reshape(m, HEADS, DIM)
        if not bool(torch.isfinite(out[:b]).all()):
            raise ValueError("non-finite MegaAttention output")
        errors, angles = [], []
        heads = [0, 7, 8, 31, 63]
        pick = sorted({0, b//2, b-1})
        for i in pick:
            cache = []
            for rows, values, remap, block in self.reference_pools:
                ix = [remap[x//block]*block+x%block for x in rows[i]]
                cache.append(values[torch.tensor(ix, device="cuda", dtype=torch.long)])
            kv = torch.cat(cache).double()
            pos = self.case.past[i]
            q = self.rotate(self.query[i, heads].double(), pos).bfloat16().double()
            scores = (q @ kv.T)*DIM**-.5
            scores = torch.cat((scores, self.sink[heads, None].double()), dim=1)
            expected = self.rotate(scores.softmax(1)[:, :-1] @ kv, pos, inverse=True)
            observed = out[i, heads].double()
            torch.testing.assert_close(observed, expected, atol=.0045, rtol=.14)
            errors.append((observed-expected).abs().max().item())
            if expected.norm().item() > 1e-8:
                angles.append(1-torch.nn.functional.cosine_similarity(observed.flatten(), expected.flatten(), dim=0).item())
        if max(angles, default=0.) > .002:
            raise ValueError("output cosine error exceeds the FP8 numerical tolerance")
        return dict(checked_rows=len(pick), max_abs=max(errors), max_cosine_error=max(angles, default=0.))
