"""Independent hot packed-page gather and fixed FlashMLA tile-service probes."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import triton
import triton.language as tl
import vllm

from benchmarks.flashinfer.mla import samples
from benchmarks.vllm.v4_decode import Case
from harness.collect.mla_gated import capture, trace
from harness.native import persist


@triton.jit
def _read_pages(
    ptr, indices, dst, stride: tl.constexpr, block: tl.constexpr, n: tl.constexpr
):
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    col = tl.arange(0, 1024)
    ix = tl.load(indices + row, row < n, 0)
    pg = ix // block
    offset = ix % block
    addr = tl.where(
        col[None, :] < 576,
        offset[:, None] * 576 + col[None, :],
        block * 576 + offset[:, None] * 8 + col[None, :] - 576,
    )
    data = tl.load(
        ptr + pg[:, None] * stride + addr, (row[:, None] < n) & (col[None, :] < 584), 0
    )
    tl.store(dst + row, tl.sum(data.to(tl.int32), 1), row < n)


def gather_probe(page, n):
    pages = n // page
    stride = triton.cdiv(584 * page, 576) * 576
    cache = torch.randint(0, 256, (pages, stride), device="cuda", dtype=torch.uint8)
    ids = (
        torch.randperm(pages, dtype=torch.int32, device="cuda")[:, None] * page
        + torch.arange(page, device="cuda", dtype=torch.int32)
    ).flatten()
    out = torch.empty_like(ids)

    def run():
        _read_pages[(triton.cdiv(n, 8),)](cache, ids, out, stride, page, n)

    timings = samples(run)
    first = cache[ids[0] // page]
    assert (
        out[0].item()
        == (first[:576].sum() + first[page * 576 : page * 576 + 8].sum()).item()
    )
    return {"page": page, "entries": n, "samples_us": timings}


def collect():
    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise RuntimeError("requires B200 and vLLM 0.32.0")
    device = torch.cuda.get_device_properties(0)
    rows = []
    gather = [
        gather_probe(page, n) for page in (2, 64) for n in (1024, 8192, 32768, 131072)
    ]
    # Synthetic raw and compressed lengths vary independently; force the split planner
    # using index-buffer capacity, even for a one-tile probe with few valid IDs.
    with TemporaryDirectory() as tmp:
        for b in (1, 12, 48, 112):
            probes = [
                (1, None, None),
                (37, None, None),
                (95, None, None),
                (48, 19, 128),
                (93, 121, 128),
                (61, 245, 256),
                (113, 447, 512),
                (11, 0, 1024),
                (93, 155, 1024),
                (49, 703, 1024),
                (115, 1405, 2048),
            ]
            if b <= 12:
                probes.extend([(61, 3971, 4096), (61, 8063, 8192)])
            for raw, extra, width in probes:
                c = Case(
                    [raw] * b,
                    None if extra is None else [extra] * b,
                    [3] * b,
                    probe_width=width,
                )
                c.run()
                graph = capture(c.run)
                traces = [trace(graph, Path(tmp)) for _ in range(3)]
                rows.append(
                    {
                        "batch": b,
                        "raw_count": raw,
                        "extra_count": extra,
                        "extra_width": width,
                        "traces": traces,
                        "splits": None
                        if c.sched.num_splits is None
                        else c.sched.num_splits.tolist(),
                    }
                )
            print("tile probes", b, flush=True)
    return {
        "device": device.name,
        "sm": device.multi_processor_count,
        "uuid": str(device.uuid),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "cuda": torch.version.cuda,
        "gather": gather,
        "tiles": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    with torch.inference_mode():
        persist(p.parse_args().out, collect())
