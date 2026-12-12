"""Detached GQA TRTLLM-gen replay with explicit HND cache state."""

import argparse
from itertools import product
from math import exp, sqrt
from pathlib import Path
from statistics import median

import torch
from flashinfer.decode import trtllm_batch_decode_with_kv_cache
from vllm import _custom_ops as ops

from attention_sim.hardware.loader import digest
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist, sha
from harness.validation.dsa_resource import require_b200

COUNTER_CASES = ((1, 16), (1, 1536), (4, 512), (4, 3072), (8, 3072), (16, 1536), (16, 7168))
CLEAN_CASES = ((4, 767), (4, 768), (4, 769), (4, 1279), (4, 1280), (4, 1281),
               (4, 3071), (4, 3072), (4, 3073), (8, 2816), (16, 47), (16, 48), (16, 49), (16, 81), (16, 6272))
FP8_CASES = ((1, 16), (1, 1100), (4, 16), (4, 560), (4, 1280), (4, 3072), (4, 5168),
             (8, 520), (8, 2720), (8, 4608), (16, 16), (16, 560), (16, 1460), (16, 2880), (16, 7040))


class Fixture:
    def __init__(self, batch, length, *, seed=219, eviction="write", fp8=False):
        self.batch, self.length = batch, length
        self.eviction = eviction
        self.fp8 = fp8
        pages = (length+15)//16
        self.table = torch.randperm(batch*pages, dtype=torch.int32, device="cuda",
                                    generator=torch.Generator(device="cuda").manual_seed(seed)).view(batch, pages)
        self.lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")
        self.offsets = torch.arange(batch+1, device="cuda", dtype=torch.int32)
        self.input = torch.full((batch, 32, 128), .125, dtype=torch.bfloat16, device="cuda")
        self.q_scale, self.k_scale, self.v_scale = (.5, .25, 2.) if fp8 else (1., 1., 1.)
        self.scales = [torch.tensor(s, device="cuda") for s in (self.q_scale, self.k_scale, self.v_scale)]
        self.query = self.quant_query().view_as(self.input) if fp8 else self.input
        dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
        self.cache = torch.empty((batch*pages, 2, 8, 16, 128), dtype=dtype, device="cuda")
        self.key_cache, self.value_cache = self.cache.unbind(1)
        self.key_cache.fill_(.125/self.k_scale)
        self.value_cache.fill_(.125/self.v_scale)
        self.out = torch.empty_like(self.input)
        self.workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
        self.evict = torch.empty((2*132644864)//4, dtype=torch.float32, device="cuda").normal_()
        self.slots = self.table[:, -1].long()*16+(length-1)%16
        self.kv_input = torch.full((batch, 8, 128), .125, dtype=torch.bfloat16, device="cuda")

    def quant_query(self):
        return ops.scaled_fp8_quant(self.input.flatten(1), self.scales[0])[0]

    def update(self):
        self.write(self.kv_input, self.kv_input)

    def write(self, key, value):
        ops.reshape_and_cache_flash(key, value, self.key_cache.transpose(1, 2),
                                    self.value_cache.transpose(1, 2), self.slots,
                                    "fp8" if self.fp8 else "auto", *self.scales[1:])

    def sweep(self):
        if self.eviction == "read":
            self.evict.sum()
        else:
            self.evict.add_(0.01)

    def run(self):
        return trtllm_batch_decode_with_kv_cache(
            query=self.query, kv_cache=(self.key_cache, self.value_cache), workspace_buffer=self.workspace,
            block_tables=self.table, seq_lens=self.lengths,
            bmm1_scale=128**-0.5*self.q_scale*self.k_scale, bmm2_scale=self.v_scale,
            out=self.out, max_seq_len=8192, backend="trtllm-gen", kv_layout="HND", max_q_len=1,
            cum_seq_lens_q=self.offsets,
        )

    def verify(self):
        if self.fp8:
            self.key_cache[self.table[0, -1].item(), 0, (self.length-1)%16, :].fill_(1./self.k_scale)
            self.value_cache[self.table[0, -1].item(), 0, (self.length-1)%16, :].fill_(.5/self.v_scale)
            weight = exp(sqrt(128)*.125*(1.-.125))
            expected = .125 + (.5-.125)*weight/(self.length-1+weight)
            actual = self.run()[0, 0].float()
            torch.testing.assert_close(actual, torch.full_like(actual, expected), rtol=.025, atol=.001)
            self.update()
            torch.testing.assert_close(self.run(), torch.full_like(self.out, .125), rtol=0, atol=0)
            return
        # A different value on the last token makes Page/Head layout observable.
        self.value_cache[self.table[0, -1].item(), 0, (self.length-1)%16, :].fill_(1.)
        actual = self.run()[0, 0].float()
        expected = .125 + .875 / self.length
        torch.testing.assert_close(actual, torch.full_like(actual, expected), rtol=.005, atol=.001)
        self.update()
        torch.testing.assert_close(self.run(), torch.full_like(self.out, .125), rtol=0, atol=0)

    def state(self, cache):
        if cache != "warm":
            self.sweep()
        if cache == "after_kv_write":
            self.update()
        elif cache == "warm":
            self.run()


def core_stages(fixture, state):
    timing = kernel_timings(fixture.run, lambda: fixture.state(state), launch_details=True)
    attention = [t for t in timing if "ForGen" in t["kernel"] or "fmhaReduction" in t["kernel"]]
    if state == "warm":
        # The first attention bundle belongs to the cache prewarm.
        if len(attention) % 2 or attention[:len(attention)//2] == []:
            raise ValueError("warm graph does not contain two attention bundles")
        half = len(attention)//2
        if [t["kernel"] for t in attention[:half]] != [t["kernel"] for t in attention[half:]]:
            raise ValueError("warm prepass and measured dispatch disagree")
        attention = attention[half:]
    if not attention or sum("ForGen" in t["kernel"] for t in attention) != 1:
        raise ValueError("expected one kernel for the measured attention main stage")
    return attention


def timed_states(fixture, *, balanced=False):
    states = ("warm", "cold", "after_kv_write")
    if balanced:
        stages = {state: [] for state in states}
        for offset in range(len(states)):
            order = states[offset:] + states[:offset]

            def replay():
                for state in order:
                    fixture.state(state)
                    fixture.run()

            timing = kernel_timings(replay, launch_details=True)
            attention = [t for t in timing if "ForGen" in t["kernel"] or "fmhaReduction" in t["kernel"]]
            if len(attention) != 4 or len({t["kernel"] for t in attention}) != 1:
                raise ValueError("balanced graph changed the observed attention bundle")
            index = 0
            for state in order:
                index += state == "warm"  # Skip the prewarm inside this graph.
                stages[state].append(attention[index])
                index += 1
        combined = {}
        for state, repeats in stages.items():
            if any(r["launch"] != repeats[0]["launch"] for r in repeats):
                raise ValueError("balanced graph changed launch geometry")
            values = [t for r in repeats for t in r["samples_us"]]
            combined[state] = [dict(repeats[0], us=median(values), samples_us=values)]
        stages = combined
    else:
        stages = {s: core_stages(fixture, s) for s in states}
    return stages, {s: [sum(t) for t in zip(*(v["samples_us"] for v in values), strict=True)]
                    for s, values in stages.items()}


def collect_counters(fp8=False):
    meta = require_b200()
    cases = ((1, 16), (1, 1100), (4, 3072), (8, 4608), (16, 2880), (16, 7040)) if fp8 else COUNTER_CASES
    for batch, k in cases:
        fixture = Fixture(batch, k, fp8=fp8, eviction="read" if fp8 else "write")
        fixture.verify()
        for state in ("warm", "cold", "after_kv_write"):
            fixture.state(state)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            fixture.run()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            print(f"counter {batch} {k} {state} {meta['uuid']}", flush=True)


def writer_timings(fixture):
    # The compiled worker materializes K after RoPE; V remains a view of QKV.
    qkv = torch.full((fixture.batch, 6144), .125, dtype=torch.bfloat16, device="cuda")
    key = fixture.kv_input.clone()
    value = qkv[:, 5120:].view_as(fixture.kv_input)

    def worker_layout():
        fixture.write(key, value)

    def with_producer():
        key.add_(0.)
        qkv.add_(0.)
        worker_layout()

    return dict(update=kernel_timings(fixture.update, launch_details=True),
                worker_layout=kernel_timings(worker_layout, launch_details=True),
                conditioned=kernel_timings(with_producer, launch_details=True),
                strides=dict(key=key.stride(), value=value.stride()),
                q_quant=kernel_timings(fixture.quant_query, launch_details=True) if fixture.fp8 else [])


def writers():
    meta = require_b200()
    rows = {kind: {str(b): writer_timings(Fixture(b, 1417, fp8=kind == "fp8", eviction="read"))
                   for b in (1, 4, 8, 16)} for kind in ("fp8", "bf16")}
    doc = dict(meta, rows=rows, collector=sha(__file__))
    return dict(doc, id=digest(doc))


def diagnostic(read_eviction=False, balanced=False, fp8=False):
    meta = require_b200()
    rows = []
    cases = FP8_CASES if fp8 else CLEAN_CASES if read_eviction else COUNTER_CASES
    for batch, k in cases:
        fixture = Fixture(batch, k, eviction="read" if read_eviction else "write", fp8=fp8)
        fixture.verify()
        stages, times = timed_states(fixture, balanced=balanced)
        writers = writer_timings(fixture) if fp8 else dict(update=kernel_timings(fixture.update, launch_details=True))
        rows.append(dict(batch=batch, length=k, times_us=times, stages=stages, **writers))
        print(batch,k,flush=True)
    doc = dict(meta, rows=rows, collector=sha(__file__), eviction="read" if read_eviction else "write",
               sampling="balanced_same_graph" if balanced else "one_graph_per_state")
    return dict(doc,id=digest(doc))


def survey(fp8=False):
    from harness.collect.worker_attention_primitives import dense

    require_b200()
    rows = []
    for b, k in product((1, 2, 4, 8, 12, 16), (1, 16, 128, 512, 1536, 3072, 7168)):
        case = dict(kind="dense", phase="decode", b=b, q=1, p=k-1, cache="fp8" if fp8 else "bf16", kv_heads=8)
        rows.append(dict(b=b, k=k, stages=dense(case, "cold", launch_details=True)))
        print(b, k, flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path,nargs="?")
    p.add_argument("--counters",action="store_true")
    p.add_argument("--survey",action="store_true")
    p.add_argument("--read-eviction",action="store_true")
    p.add_argument("--balanced",action="store_true")
    p.add_argument("--fp8",action="store_true")
    p.add_argument("--writers", action="store_true")
    a = p.parse_args()
    if a.counters:
        collect_counters(a.fp8)
    elif a.survey:
        persist(a.out, survey(a.fp8))
    elif a.writers:
        persist(a.out, writers())
    else:
        persist(a.out,diagnostic(a.read_eviction,a.balanced,a.fp8))
