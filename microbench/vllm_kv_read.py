"""Standalone reads from permuted private 64-token pages in the packed BF16 KV layout."""

import sys
import torch
import triton
import triton.language as tl

from microbench.vllm_probes import sample
from harness.native import persist, sha


@triton.jit
def gather_pages(KV, TABLE, OUT, length, pages, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.int32)
    for i in range(pages):
        page = tl.load(TABLE + c * pages + i)
        packed = tl.load(KV + page * BLOCK + idx, i * 64 + idx // 128 < length, 0)
        acc += packed
    tl.store(OUT + c, tl.sum(acc, 0))


def collect(out):
    torch.manual_seed(73)
    rows = []
    for part, cs, ks in (
        ("train", (1, 8, 32, 148, 149, 296, 592), (1, 64, 256, 512, 1024, 2048, 4096)),
        ("test", (16, 96, 192, 320), (128, 257, 511, 513, 1536)),
    ):
        for c in cs:
            for k in ks:
                pages = triton.cdiv(k, 64)
                # A 32-bit word contains two BF16 values.
                kv = torch.ones(c * pages, 8192, device="cuda", dtype=torch.int32)
                table = torch.randperm(c * pages, device="cuda", dtype=torch.int32)
                dst = torch.empty(c, device="cuda", dtype=torch.int32)
                fn = lambda: gather_pages[(c,)](
                    kv, table, dst, k, pages, 8192, num_warps=16, num_stages=1
                )
                times = sample(fn)
                if not torch.all(dst == k * 128):
                    raise ValueError("incomplete page read")
                rows.append(
                    dict(
                        probe="kv_read",
                        ctas=c,
                        rows=1,
                        tokens=k,
                        partition=part,
                        samples_us=times,
                    )
                )
    persist(
        out,
        dict(
            device=str(torch.cuda.get_device_properties(0)),
            source_sha256=sha(__file__),
            samples=rows,
        ),
    )


if __name__ == "__main__":
    collect(sys.argv[1])
