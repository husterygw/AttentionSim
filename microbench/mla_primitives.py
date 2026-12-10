"""Independent B200 primitive probes; no vLLM timing enters the profile."""

import argparse
from pathlib import Path
import torch
import triton
import triton.language as tl
from harness.native import persist


@triton.jit
def _start(out):
    tl.store(out, tl.program_id(0))


@triton.jit
def _page(cache, pages, out):
    pid = tl.program_id(0)
    page = tl.load(pages + pid // 36)
    x = tl.load(cache + page * 36864 + pid % 36 * 1024 + tl.arange(0, 1024))
    tl.store(out + pid, tl.sum(x.to(tl.float32), axis=0))


@triton.jit
def _tile(q, cache, out, H: tl.constexpr):
    # Private output per CTA; operand reuse isolates local QK, softmax and PV.
    pid = tl.program_id(0)
    h = tl.arange(0, H)
    t = tl.arange(0, 64)
    d = tl.arange(0, 64)
    s = tl.full((H, 64), 0, tl.float32)
    for i in tl.static_range(9):
        a = tl.load(q + h[:, None] * 576 + i * 64 + d[None, :])
        c = tl.load(cache + t[:, None] * 576 + i * 64 + d[None, :])
        s = tl.dot(a, tl.trans(c), acc=s)
    s = s * (192.0**-0.5)
    m = tl.max(s, 1)
    p = tl.exp(s - m[:, None])
    l = tl.sum(p, 1)
    for i in tl.static_range(8):
        v = tl.load(cache + t[:, None] * 576 + i * 64 + d[None, :])
        o = tl.dot(p.to(tl.bfloat16), v) / l[:, None]
        tl.store(out + (pid * H + h[:, None]) * 512 + i * 64 + d[None, :], o)


@triton.jit
def _merge(x, lse, y, S: tl.constexpr):
    h = tl.program_id(0)
    s = tl.arange(0, S)
    d = tl.arange(0, 512)
    l = tl.load(lse + h * S + s)
    w = tl.exp(l - tl.max(l, 0))
    a = tl.load(x + (h * S + s[:, None]) * 512 + d[None, :])
    z = tl.sum(a * w[:, None], 0) / tl.sum(w, 0)
    tl.store(y + h * 512 + d, z)


def collect(out):
    from benchmarks.flashinfer.mla import samples

    device = torch.cuda.get_device_properties(0)
    if "B200" not in device.name:
        raise ValueError("requires B200")
    torch.manual_seed(7301)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    sm = device.multi_processor_count
    rows = []

    def measure(name, size, count, fn):
        rows.append(
            dict(primitive=name, size=size, count=count, samples_us=samples(fn))
        )
        print(name, size, count, flush=True)

    out1 = torch.empty(1, device="cuda")
    measure("launch", 1, 1, lambda: _start[(1,)](out1))
    for pages in (256, 8192):
        x = torch.randn(pages, 64, 576, **opts)
        ids = torch.randperm(pages, device="cuda", dtype=torch.int32)
        z = torch.empty(pages * 36, device="cuda")
        measure("page", 64, pages, lambda: _page[(pages * 36,)](x, ids, z))
        del x, z
    for h in (16, 32, 64):
        q = torch.randn(h, 576, **opts)
        cache = torch.randn(64, 576, **opts)
        for count in (1, sm * 8):
            z = torch.empty(count, h, 512, **opts)
            measure("tile", h, count, lambda: _tile[(count,)](q, cache, z, h))
    for s in (2, 8, 32):
        for count in (1, sm * 4):
            x = torch.randn(count, s, 512, device="cuda")
            l = torch.randn(count, s, device="cuda")
            z = torch.empty(count, 512, **opts)
            measure("merge", s, count, lambda: _merge[(count,)](x, l, z, s))
    persist(
        out,
        dict(
            device=device.name,
            sm=sm,
            uuid=str(device.uuid),
            torch=torch.__version__,
            triton=triton.__version__,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    collect(p.parse_args().out)
