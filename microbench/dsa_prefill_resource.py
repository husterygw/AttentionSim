"""Independent B200 service probes and controlled SM100 head128 interventions."""
import argparse
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from vllm.v1.attention.backends.mla.sparse_utils import triton_convert_req_index_to_global_index
from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

from attention_sim.hardware.loader import digest
from triton.tools.tensor_descriptor import TensorDescriptor
from benchmarks.vllm.dsa_prefill_core import sample
from harness.native import persist, sha
from harness.validation.dsa_resource_cases import COUNTS, VARIANTS, operands


@triton.jit
def _gather(desc, ids, out):
    rows = tl.program_id(0) * 128 + tl.arange(0, 128)
    offsets = tl.load(ids + rows)
    col = tl.program_id(1)
    values = desc.gather(offsets, col * 64)
    tl.store(out + rows * 9 + col, tl.sum(values.to(tl.float32), 1))


@triton.jit
def _soft_step(x, out, repeats: tl.constexpr):
    # Each program handles 16 independent 128-score rows.
    i = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    val = tl.reshape(tl.load(x + i), (16, 128))
    for _ in range(repeats):
        val = tl.exp2(val - tl.max(val, 1)[:, None])
        val = val / tl.sum(val, 1)[:, None]
    tl.store(out + i, tl.reshape(val, (2048,)))


def remap(ids, req, table):
    return triton_convert_req_index_to_global_index(
        req, table, ids, NUM_TOPK_TOKENS=2048, return_valid_counts=True
    )


def observe(name, fn, counters):
    if counters:
        fn()
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range(name):
            fn()
        torch.cuda.synchronize()
        return []
    return sample(fn)


def primitives(counters):
    rows = {}
    torch.manual_seed(817)
    for size, tier in ((16384, "resident"), (262144, "streaming")):
        cache = torch.randn(size, 576, device="cuda", dtype=torch.bfloat16)
        out = torch.empty((size, 9), device="cuda")
        desc = TensorDescriptor.from_tensor(cache, [1, 64])
        for pattern in ("ordered", "shuffled"):
            ids = (torch.arange(size, device="cuda") if pattern == "ordered"
                   else torch.randperm(size, device="cuda")).int()
            name = f"gather_{tier}_{pattern}"
            rows[name] = observe(name, lambda: _gather[(size // 128, 9)](desc, ids, out), counters)
            if not torch.allclose(out[:8].sum(1), cache[ids[:8].long()].float().sum(1), atol=1e-3):
                raise ValueError("gather checksum")
    # Measure a row-normalisation service rate with repeated register-resident work.
    x = torch.randn(2048 * 2048, device="cuda")
    out = torch.empty_like(x)
    for repeats in (1, 33):
        name = f"soft_{repeats}"
        rows[name] = observe(name, lambda: _soft_step[(2048,)](x, out, repeats), counters)
    for count in (1, 4096):
        ids = torch.arange(2048, dtype=torch.int32, device="cuda").repeat(count, 1)
        table = torch.arange(32, dtype=torch.int32, device="cuda")[None, :]
        req = torch.zeros(count, device="cuda", dtype=torch.int32)
        name = f"map_{count}"
        rows[name] = observe(name, lambda: remap(ids, req, table), counters)
    return rows


def cases(counters, row_axis=(37, 148, 296), counts_axis=COUNTS):
    results = []
    for rows in row_axis:
        torch.manual_seed(127)
        q = torch.randn(rows, 128, 576, dtype=torch.bfloat16, device="cuda")
        kv = torch.randn(16, 64, 1, 576, dtype=q.dtype, device="cuda")
        for k in counts_axis:
            for variant in VARIANTS:
                if counters and (rows != 148 or k not in (128, 129, 512)):
                    continue
                base, pages, slots = operands(rows, k, variant)
                physical = torch.empty_like(kv)
                physical[torch.as_tensor(pages, device="cuda")] = kv
                cache = physical.view(-1, 1, 576)
                ids = torch.full((rows, 1, 2048), -1, dtype=torch.int32, device="cuda")
                ids[:, 0, :k] = torch.as_tensor(slots, device="cuda")
                counts = torch.full((rows,), k, dtype=torch.int32, device="cuda")
                logical = torch.full_like(ids[:, 0], -1)
                logical[:, :k] = torch.as_tensor(base, device="cuda")
                req = torch.zeros(rows, dtype=torch.int32, device="cuda")
                table = torch.as_tensor(pages, device="cuda", dtype=torch.int32)[None, :]
                def mapping():
                    return remap(logical, req, table)
                mapped, valid = mapping()
                if not torch.equal(mapped, ids[:, 0]) or not torch.equal(valid, counts):
                    raise ValueError("native remap or valid length mismatch")
                def fused():
                    return flash_mla_sparse_fwd(q, cache, ids, 576**-0.5, topk_length=counts)[0]
                out = fused()[0, 0].float()
                refkv = kv.view(-1, 576)[torch.as_tensor(base[0], device="cuda")].float()
                ref = ((refkv @ q[0, 0].float()) * 576**-0.5).softmax(0) @ refkv[:, :512]
                torch.testing.assert_close(out, ref, rtol=0.05, atol=0.012)
                tag = f"fused_{rows}_{k}_{variant}"
                results.append(dict(rows=rows, k=k, variant=variant,
                                    mapping_us=observe(tag.replace("fused", "remap"), mapping, counters),
                                    samples_us=observe(tag, fused, counters)))
    return results


def cache_controls(counters):
    """Identical row addresses, with cache preparation outside the timed region."""
    size = 16384
    torch.manual_seed(817)
    cache = torch.randn(size, 576, device="cuda", dtype=torch.bfloat16)
    ids = torch.randperm(size, device="cuda", dtype=torch.int32)
    out = torch.empty((size, 9), device="cuda")
    desc = TensorDescriptor.from_tensor(cache, [1, 64])
    def gather():
        _gather[(size // 128, 9)](desc, ids, out)
    evict = torch.randn(96 * 1024**2, device="cuda")
    graph = torch.cuda.CUDAGraph()
    gather()
    with torch.cuda.graph(graph):
        gather()
    result = {}
    for state in ("warm", "cold"):
        tag = "cache_" + state
        result[tag] = []
        for _ in range(1 if counters else 21):
            if state == "warm":
                graph.replay()
            else:
                evict.sum()
            torch.cuda.synchronize()
            if counters:
                with torch.cuda.nvtx.range(tag):
                    gather()
                torch.cuda.synchronize()
            else:
                start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                graph.replay()
                stop.record()
                stop.synchronize()
                result[tag].append(start.elapsed_time(stop) * 1000)
    return result


def native_counters(counters):
    from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, module
    from benchmarks.vllm.dsa_prefill_core import Core

    if not counters:
        raise ValueError("use --counters for native counter diagnostics")
    with module.runtime() as cfg:
        runner = Runner(cfg)
        for b, n in ((1, 127), (1, 3072)):
            prompt = Case(runner, b, n, 72973 + b * 31 + n)
            with prompt.context("eager"):
                core = Core(prompt, archived=n == 3072)
                # Preserve the warm graph timing fixture's chained remap + fused execution.
                core.verify()
                for _ in range(4):
                    core.run()
                torch.cuda.synchronize()
                with torch.cuda.nvtx.range(f"native_{b}_{n}"):
                    core.run()
                torch.cuda.synchronize()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("primitives", "cases", "cache", "native"))
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--counters", action="store_true")
    p.add_argument("--lock", type=Path)
    a = p.parse_args()
    from harness.validation.mla_eval import verified
    if a.action == "cases" and not a.lock:
        p.error("cases requires frozen predictions via --lock")
    forecast = verified(a.lock)["id"] if a.lock else None
    actions = dict(primitives=primitives, cases=cases, cache=cache_controls, native=native_counters)
    if a.action == "cases" and "case_axes" in verified(a.lock):
        axes = verified(a.lock)["case_axes"]
        result = cases(a.counters, axes["rows"], axes["valid"])
    else:
        result = actions[a.action](a.counters)
    if not a.counters:
        doc = dict(device=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid),
                   forecast_id=forecast, collector=sha(__file__), rows=result)
        persist(a.out, dict(doc, id=digest(doc)))
