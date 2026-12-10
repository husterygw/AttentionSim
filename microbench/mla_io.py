"""Measure page throughput and the BF16 partial-output / float2 statistics layout."""

import argparse
import ctypes as C
from pathlib import Path
import subprocess
import tempfile

import torch
import triton
import triton.language as tl

from benchmarks.flashinfer.mla import samples
from harness.native import persist, sha


@triton.jit
def _partial(x, stats, out, S: tl.constexpr, T: tl.constexpr, WRITE: tl.constexpr):
    # tiles laid out [group,split,head,512], float2 stats per partial row
    row = tl.program_id(0)
    h = row % T
    g = row // T
    s = tl.arange(0, triton.next_power_of_2(S))
    d = tl.arange(0, 512)
    idx = (g * S + s) * T + h
    if WRITE:
        z = tl.load(out + row * 512 + d)
        tl.store(
            x + idx[:, None] * 512 + d[None, :],
            z[None, :] + tl.zeros((triton.next_power_of_2(S), 512), tl.float32),
            mask=s[:, None] < S,
        )
        tl.store(stats + idx * 2, 0.0, mask=s < S)
        tl.store(stats + idx * 2 + 1, 1.0, mask=s < S)
    else:
        m = tl.load(stats + idx * 2, mask=s < S, other=-float("inf"))
        mass = tl.load(stats + idx * 2 + 1, mask=s < S, other=0.0)
        w = tl.exp(m - tl.max(m, 0)) * mass
        a = tl.load(x + idx[:, None] * 512 + d[None, :], mask=s[:, None] < S, other=0)
        tl.store(out + row * 512 + d, tl.sum(a * w[:, None], 0) / tl.sum(w, 0))


def collect(out, fp8=False):
    element_bytes = 1 if fp8 else 2
    page_bytes = 64 * 576 * element_bytes
    props = torch.cuda.get_device_properties(0)
    if "B200" not in props.name:
        raise ValueError("requires B200")
    rows = []
    source = Path(__file__).parent / "cuda/mla/latent_pages.cu"
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "pages.so"
        subprocess.run(
            [
                "/usr/local/cuda/bin/nvcc",
                "-shared",
                "-Xcompiler=-fPIC",
                "-arch=sm_100a",
                "-O3",
                f"-DMLA_ELEMENT_BYTES={element_bytes}",
                str(source),
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = C.CDLL(str(so))
        lib.read_pages.argtypes = [C.c_void_p] * 3 + [C.c_int] * 2 + [C.c_void_p]
        if lib.initialize_pages():
            raise RuntimeError("page kernel shared memory")
        for n in (1, 8, 32, 148, 592):
            for tier in ("l2", "hbm"):
                per = 32 if tier == "l2" else max(32, (8192 + n - 1) // n)
                unique = min(n * per, 512) if tier == "l2" else n * per
                x = torch.ones(
                    unique, page_bytes // 4, device="cuda", dtype=torch.int32
                )
                ids = (torch.randperm(n * per, device="cuda") % unique).int()
                z = torch.zeros(n, device="cuda", dtype=torch.int32)

                def run():
                    if lib.read_pages(
                        x.data_ptr(),
                        ids.data_ptr(),
                        z.data_ptr(),
                        n,
                        per,
                        torch.cuda.current_stream().cuda_stream,
                    ):
                        raise RuntimeError("page launch failed")

                run()
                if not (z == per).all().item():
                    raise ValueError("page checksum")
                rows.append(
                    dict(
                        kind="page",
                        workers=n,
                        tier=tier,
                        bytes=n * per * page_bytes,
                        unique_bytes=unique * page_bytes,
                        samples_us=samples(run),
                    )
                )
    for t in (8, 16, 64):
        for s in (2, 8, 32):
            for heads in (t, 8 * t, 4096, 8192):
                outbuf = torch.randn(heads, 512, device="cuda", dtype=torch.bfloat16)
                x = torch.empty(heads * s, 512, device="cuda", dtype=torch.bfloat16)
                stats = torch.empty(heads * s, 2, device="cuda")
                initial = outbuf.clone()
                for write in (True, False):

                    def run():
                        _partial[(heads,)](x, stats, outbuf, s, t, write)

                    rows.append(
                        dict(
                            kind="publish" if write else "reduce",
                            tile=t,
                            splits=s,
                            heads=heads,
                            samples_us=samples(run),
                        )
                    )
                torch.testing.assert_close(initial, outbuf)
    persist(
        out,
        dict(
            device=props.name,
            page_bytes=page_bytes,
            source_sha256=sha(source),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--fp8", action="store_true")
    a = p.parse_args()
    collect(a.out, a.fp8)
