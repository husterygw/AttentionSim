"""Prepared V4.1 native compressor and independent numerical slot checks."""

from dataclasses import replace

import torch
from torch.nn import functional as F
from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import fused_save_compress_norm, rope_quant_insert
from vllm.models.deepseek_v41.common.ops.indexer_k_store import indexer_k_norm_rope_store

from attention_sim.paths.deepseek_v41.compressor import STATE_ROWS, geometry
from attention_sim.paths.deepseek_v41.decode import physical_rows
from benchmarks.vllm.v41_decode_resource import Case as Core, bound_pool
from benchmarks.vllm.v41_indexer import Case as Indexer
from microbench.v41_compressor_worker import record_bytes

EPS = 1e-6


def pool(rows, layout, kind, dtype):
    dims, stride = layout[kind], layout[kind+"_strides"]
    return torch.empty_strided((rows, *dims), stride, dtype=dtype, device="cuda")


def rotate(x, theta):
    y = x.clone()
    even, odd = x[-64::2], x[-63::2]
    c, s = theta.double().chunk(2)
    y[-64::2], y[-63::2] = even*c-odd*s, odd*c+even*s
    return y


def rms(x, weight):
    return (x * (x.square().mean()+EPS).rsqrt() * weight.double()).bfloat16()


def nvfp4_decode(value, scales):
    code = torch.stack((value & 15, value >> 4), dim=1).flatten()
    magnitude = value.new_tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.float64)
    return magnitude[(code & 7).long()]*torch.where(code < 8, 1., -1.)*scales.repeat_interleave(16)


class Case:
    def __init__(self, case, layout, seed):
        torch.manual_seed(seed)
        self.case, self.ratio = case, case.ratio
        g = geometry(case)
        b, m = g["batch"], g["graph_batch"]
        self.b, self.m = b, m
        options = dict(device="cuda")
        self.raw = torch.randn(m, 512*self.ratio, **options)*.4
        self.pos = torch.tensor((*case.past, *((0,)*(m-b))), dtype=torch.int64, **options)
        self.valid = tuple(g["published_records"])
        # Exercise multiple page offsets and distinct request pages. The
        # standalone verifier also owns the next unwritten C2 row.
        page = layout["main"][0]
        self.targets = tuple((i+1)*page+(p//self.ratio)%page for i, p in enumerate(case.past))
        slots = tuple(s if n is not None else -1 for s, n in zip(self.targets, self.valid, strict=True))
        self.main_slots = self.pos.new_tensor((*slots, *((-1,)*(m-b))))
        self.index_slots = self.main_slots.clone()
        self.main = pool(b+1, layout, "main", torch.uint8)
        self.index = pool(b+1, layout, "index", torch.uint8)
        self.ring = self.state_slots = self.query_start = self.requests = self.previous = None
        if self.ratio == 2:
            self.ring = pool(b+1, layout, "ring", torch.float32)
            self.previous = torch.randn(b, 1024, **options)*.4
            ring_slots = tuple((i+1)*STATE_ROWS+p%STATE_ROWS for i, p in enumerate(case.past))
            self.state_slots = self.pos.new_tensor((*ring_slots, *((-1,)*(m-b))))
            self.query_start = torch.arange(m+1, device="cuda", dtype=torch.int32).clamp_max_(b)
            self.requests = torch.arange(m, device="cuda", dtype=torch.int32)
            for i, p in enumerate(case.past):
                self.ring[i+1, (p-1)%STATE_ROWS].copy_(self.previous[i])
        self.norm = torch.linspace(.54, 1.31, 512, device="cuda", dtype=torch.bfloat16)
        self.index_norm = torch.linspace(.65, 1.45, 128, device="cuda", dtype=torch.bfloat16)
        self.weight = (torch.randn(128, 512, **options)*.04).bfloat16()
        self.latent = torch.zeros(m, 512, dtype=torch.bfloat16, **options)
        freq = 160000. ** (-torch.arange(0, 64, 2, **options)/64)
        angle = torch.outer(torch.arange(max(case.past)+1, **options).float(), freq)
        self.rope = torch.cat((angle.cos(), angle.sin()), dim=1)
        self.aux = torch.cuda.Stream()

    def save(self):
        slots = self.state_slots if self.ratio == 2 else self.main_slots
        fused_save_compress_norm(self.raw, self.pos, self.ring, slots, self.query_start,
                                 self.requests, self.norm, EPS, self.ratio, self.latent)

    def store_main(self):
        rope_quant_insert(self.latent, self.pos, self.rope, self.main, self.main_slots, self.ratio)

    def project(self):
        return F.linear(self.latent, self.weight)

    def store_index(self, value):
        indexer_k_norm_rope_store(value, self.pos, self.rope, self.index_norm, EPS,
                                  self.index, self.index_slots, self.ratio, False)

    def serial(self):
        self.save()
        self.store_main()
        self.store_index(self.project())

    def run(self):
        self.save()
        caller = torch.cuda.current_stream()
        self.aux.wait_stream(caller)
        with torch.cuda.stream(self.aux):
            self.store_main()
        self.store_index(self.project())
        caller.wait_stream(self.aux)

    def verify(self):
        marker = 0x55
        if self.ring is not None:
            self.ring[0].fill_(1777.)
        self.main[0].fill_(marker)
        self.index[0].fill_(marker)
        writes = []
        for slot in self.targets:
            main = record_bytes(self.main, slot, 256)
            index = record_bytes(self.index, slot, 128)
            for part in (*main, *index):
                part.fill_(marker)
            writes.append((main, index))
        self.run()
        for pool in (self.main, self.index):
            if not bool((pool[0] == marker).all()):
                raise ValueError("padding wrote the null page")
        if self.ring is not None and not bool((self.ring[0] == 1777.).all()):
            raise ValueError("padding wrote the null ring")
        maximum = dict(latent=0., main=0., index=0.)
        for i, (p, n, (main, index)) in enumerate(zip(self.case.past, self.valid, writes, strict=True)):
            raw = self.raw[i].double()
            if self.ring is not None:
                torch.testing.assert_close(self.ring[i+1, p%STATE_ROWS], self.raw[i], rtol=0, atol=0)
            if n is None:
                if any(bool((part != marker).any()) for part in (*main, *index)):
                    raise ValueError("open C2 group changed an unpublished cache record")
                continue
            if self.ratio == 2:
                pair = torch.stack((self.previous[i].double(), raw))
                kv, scores = pair.chunk(2, dim=1)
                source = (kv*scores.softmax(dim=0)).sum(0)
            else:
                source = raw
            latent = rms(source, self.norm)
            torch.testing.assert_close(self.latent[i].double(), latent.double(), rtol=.008, atol=.004)
            maximum["latent"] = max(maximum["latent"], (self.latent[i].double()-latent.double()).abs().max().item())
            theta = self.rope[(p//self.ratio)*self.ratio]
            y = rotate(latent.double(), theta)
            mscale = main[1].view(torch.float8_e4m3fn).double()
            expected_scale = (y.abs().reshape(32, 16).amax(1)/6).clamp(.001953125, 448).to(torch.float8_e4m3fn).double()
            torch.testing.assert_close(mscale, expected_scale, rtol=.125, atol=.003)
            decoded = nvfp4_decode(main[0], mscale)
            levels = y.new_tensor([-6, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3, 4, 6])
            error = (decoded-y).abs()
            quant_error = (y[:, None]-mscale.repeat_interleave(16)[:, None]*levels[None]).abs().amin(1)
            torch.testing.assert_close(error, quant_error, rtol=0., atol=.016)
            maximum["main"] = max(maximum["main"], error.max().item())
            index_y = rms((self.weight.double()@latent.double()).bfloat16().double(), self.index_norm)
            index_y = rotate(index_y.double(), theta).bfloat16().double()
            index_scale = index[1].view(torch.float32).double()
            want_scale = 2.0**torch.ceil(torch.log2(index_y.abs().amax().clamp_min(1e-4)/448.))
            torch.testing.assert_close(index_scale.squeeze(), want_scale, rtol=0., atol=0.)
            actual_index = index[0].view(torch.float8_e4m3fn).double()*index_scale
            expected_index = (index_y/want_scale).clamp(-448, 448).to(torch.float8_e4m3fn).double()*want_scale
            torch.testing.assert_close(actual_index, expected_index, rtol=.075, atol=.012)
            maximum["index"] = max(maximum["index"], (actual_index-expected_index).abs().max().item())
        return dict(published=sum(n is not None for n in self.valid), max_abs=maximum)


class Pipeline:
    """The actual writer allocations are the inputs of both consumer kernels."""

    def __init__(self, writer, cfg, index_spec, index_layout, core_case, core_layout, seed):
        self.writer = writer
        self.indexer = Indexer(cfg, index_spec, index_layout, seed)
        self.core = Core(core_case, core_layout, seed+1)
        r = writer.ratio
        page = core_layout["compressed"]["shape"][0]
        visible = [(p+1)//r for p in writer.case.past]
        tables = core_case.compressed_pages
        rows = tuple(tuple(table[j//page]*page+j%page for j in range(n))
                     for table, n in zip(tables, visible, strict=True))
        self.core.extra_pool, values, remap = bound_pool(rows, core_layout["compressed"], fp4=True)
        self.values, self.remap, self.page = values, remap, page
        writer.main = self.core.extra_pool.squeeze(-2)
        writer.index = self.indexer.cache
        main = [-1 if n is None else rows[i][n] for i, n in enumerate(writer.valid)]
        index = [-1 if n is None else int(self.indexer.table[i, n//page])*page+n%page
                 for i, n in enumerate(writer.valid)]
        writer.main_slots = writer.pos.new_tensor(main)
        writer.index_slots = writer.pos.new_tensor(index)
        self.previous = tuple((i, row[-1]) for i, row in enumerate(rows) if row and writer.valid[i] is None)
        self.core.mapping = (self.indexer.out, *self.core.mapping[1:])

    def run(self):
        self.writer.run()
        self.indexer.run()
        self.core.run()

    def verify(self):
        before = [tuple(s.clone() for s in record_bytes(self.writer.main, slot, 256))
                  for _, slot in self.previous]
        self.writer.run()
        for (_, slot), parts in zip(self.previous, before, strict=True):
            for written, previous in zip(record_bytes(self.writer.main, slot, 256), parts, strict=True):
                torch.testing.assert_close(written, previous, rtol=0, atol=0)
        for slot in self.writer.main_slots.tolist():
            if slot >= 0:
                data, scale = record_bytes(self.writer.main, slot, 256)
                block, row = divmod(slot, self.page)
                self.values[self.remap[block]*self.page+row].copy_(nvfp4_decode(
                    data, scale.view(torch.float8_e4m3fn).double()).bfloat16())
        indexed = self.indexer.verify()
        selected = tuple(tuple(x for x in row if x >= 0) for row in self.indexer.out.tolist())
        actual = replace(self.core.case, selected=selected)
        raw, extra = physical_rows(actual)
        self.core.expected = raw, extra
        self.core.reference_pools[-1] = (extra, self.values, self.remap, self.page)
        numeric = self.core.verify()
        return dict(selected=indexed["counts"], score_abs=indexed["max_score_abs_error"],
                    previous_rows_checked=len(self.previous), core=numeric)
