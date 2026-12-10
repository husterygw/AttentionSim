"""Measure vLLM scale/cast, cache publication and paged reads independently."""

from pathlib import Path
import sys
import tempfile
import torch
import triton
import triton.language as tl
from benchmarks.flashinfer.vllm_local import operator
from microbench.vllm_probes import sample
from harness.native import persist, sha


@triton.jit
def read_pages(KV, TABLE, OUT, length, pages, WORDS: tl.constexpr):
    c = tl.program_id(0)
    idx = tl.arange(0, 64 * WORDS)
    acc = tl.full((64 * WORDS,), 0, tl.int32)
    for i in range(pages):
        page = tl.load(TABLE + c * pages + i)
        acc += tl.load(KV + page * 64 * WORDS + idx, i * 64 + idx // WORDS < length, 0)
    tl.store(OUT + c, tl.sum(acc, 0))


def collect(out):
    rows = []

    def add(name, axes, fn):
        rows.append(dict(probe=name, **axes, samples_us=sample(fn)))

    with (
        tempfile.TemporaryDirectory() as folder,
        torch.inference_mode(),
        operator(
            dict(
                shape=[1, 8, 2, 1, 0], phase="generation", window=0, cache_dtype="fp8"
            ),
            folder,
        ) as op,
    ):
        layer = op["layer"]
        for n in (1, 8, 32, 128, 512, 2048, 8192, 32768, 131072, 524288, 1000000):
            q = torch.randn(n, 128, dtype=torch.bfloat16, device="cuda")
            add(
                "quant_q",
                dict(head_vectors=n),
                lambda: layer.query_quant(q, layer._q_scale),
            )
        for g in (1, 4, 16, 64):
            for n in (1, 16, 128, 1024, 8192, 32768):
                if n * g > 1_000_000:
                    continue
                x = torch.randn(n, g, 128, dtype=torch.bfloat16, device="cuda")
                v = torch.randn_like(x)
                pages = triton.cdiv(n, 64)
                buf = torch.empty((pages, g, 64, 256), device="cuda", dtype=torch.uint8)
                slots = (
                    torch.randperm(pages, device="cuda")[:, None] * 64
                    + torch.arange(64, device="cuda")
                ).flatten()[:n]
                kc, vc = buf.transpose(1, 2).split(128, -1)

                def update():
                    torch.ops._C_cache_ops.reshape_and_cache_flash(
                        x, v, kc, vc, slots, "fp8", layer._k_scale, layer._v_scale
                    )

                add("update", dict(tokens=n, kv_heads=g), update)
        for c in (1, 8, 32, 148, 149, 296, 592):
            for k in (1, 64, 256, 512, 1024, 2048, 4096):
                pages = triton.cdiv(k, 64)
                table = torch.randperm(c * pages, device="cuda", dtype=torch.int32)
                words = 64
                buf = torch.ones(
                    c * pages, 64 * words, device="cuda", dtype=torch.int32
                )
                dst = torch.empty(c, device="cuda", dtype=torch.int32)

                def run():
                    read_pages[(c,)](
                        buf, table, dst, k, pages, words, num_warps=16, num_stages=1
                    )

                add("kv_read", dict(ctas=c, tokens=k), run)
                if not bool(torch.all(dst == k * words)):
                    raise ValueError("page checksum failed")
    persist(
        out,
        dict(
            device=str(torch.cuda.get_device_properties(0)),
            source_sha256=sha(__file__),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    collect(sys.argv[1])
