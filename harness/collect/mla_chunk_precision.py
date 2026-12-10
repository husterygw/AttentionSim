"""Run paired B200 measurements on a locked suite, retaining per-boundary GPU traces."""

import argparse
from pathlib import Path

import torch
import vllm
import flashinfer

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer import mla_chunk as bench
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_prefill import environment
from harness.collect.mla_measure import launches
from harness.native import persist, sha
from harness.validation.mla_chunk_precision import SCALES, BOUNDARIES
from harness.validation.mla_eval import verified


def check_sequence(cfg, mode):
    torch.manual_seed(9057)
    scale = SCALES[mode]
    table = torch.randperm(12, device="cuda", dtype=torch.int32).reshape(1, -1)
    cache = (torch.randn(12, 64, 576, **bench.OPTS) / scale).to(bench.FP8)
    state = (table, cache, bench.Projection(2))
    past = 65

    def logical():
        return cache.view(torch.uint8)[table[0].long()].reshape(-1, 576)

    expected = logical()[:past].clone()
    rows = []
    for q in (17, 384, 137):
        op = bench.Operator(
            cfg,
            (1, 2, past, q),
            workspace=256,
            state=state,
            mode=mode,
            cache_scale=scale,
        )
        expected = torch.cat(
            [expected, (op.packed / scale).to(bench.FP8).view(torch.uint8)]
        )
        err = op.verify()
        past += q
        torch.testing.assert_close(logical()[:past], expected, atol=0, rtol=0)
        rows.append(dict(shape=op.shape, chunks=op.plan(), max_abs=err))
    return rows


def scale_check(cfg):
    torch.manual_seed(232)
    op = bench.Operator(
        cfg, (1, 4, 193, 17), workspace=128, mode="fp8_compute", cache_scale=0.25
    )
    chunk = op.context.chunks[0]
    op.gather(chunk)
    n = chunk.num_context_tokens
    encoded = op.cache.view(torch.uint8)[op.table[0].long()].reshape(-1, 576)[:n]
    raw_gather = torch.equal(encoded, op.context.workspace[:n].view(torch.uint8))
    try:
        error = op.verify()
    except AssertionError as e:
        return dict(
            shape=op.shape,
            scale=0.25,
            raw_gather=raw_gather,
            passed=False,
            error=str(e),
        )
    return dict(
        shape=op.shape, scale=0.25, raw_gather=raw_gather, passed=True, max_abs=error
    )


def collect(lock, out, work):
    lock = verified(lock)
    meta = dict(
        forecast_id=lock["id"],
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        flashinfer=flashinfer.__version__,
        vllm=vllm.__version__,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        operator_sha=sha(bench.__file__),
        collector_sha=sha(__file__),
    )
    names = list(SCALES)
    rows = []
    with environment() as cfg:
        chain = {m: check_sequence(cfg, m) for m in names if m != "bf16"}
        diagnostic = scale_check(cfg)
        for i, pred in enumerate(lock["rows"]):
            shape = pred["shape"]
            row = dict(shape=shape, modes={})
            for m in names[i % 3 :] + names[: i % 3]:
                cp = work / digest(meta) / f"{i}-{m}.json"
                if cp.is_file():
                    result = verified(cp)["result"]
                else:
                    torch.manual_seed(33000 + i)
                    op = bench.Operator(cfg, shape, mode=m, cache_scale=SCALES[m])
                    chunks = op.plan()
                    if chunks != pred["forecast"][m]["schedule"]["chunks"]:
                        raise ValueError("unexpected vLLM history plan")
                    err = op.verify()
                    trace = launches(op.forward)
                    times = {
                        k: samples(fn)
                        for k, fn in zip(
                            BOUNDARIES, (op.core, op.forward, op.total), strict=True
                        )
                    }
                    result = dict(
                        chunks=chunks,
                        backend=op.backend.get_name(),
                        max_abs=err,
                        launches=trace,
                        samples_us=times,
                    )
                    del op
                    persist(cp, dict(result=result, id=digest(dict(result=result))))
                row["modes"][m] = result
            rows.append(row)
            print(i + 1, shape, flush=True)
    doc = dict(**meta, successive=chain, nonunit_compute=diagnostic, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("lock", "out", "work"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    collect(a.lock, a.out, a.work)
