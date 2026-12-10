"""Partial paged BF16 QK/statistics and synthetic-weight PV, with split publication."""

import torch
import triton
import triton.language as tl


@triton.jit
def paged_service(
    Q, KV, TABLE, OUT, length, pages, valid_rows, M: tl.constexpr, MODE: tl.constexpr
):
    c = tl.program_id(0)
    r = tl.arange(0, M)
    t = tl.arange(0, 256)
    d = tl.arange(0, 128)
    q = tl.load(
        Q + (c * M + r[:, None]) * 128 + d[None, :], r[:, None] < valid_rows, 0.0
    )
    acc = tl.full((M, 128), 0, tl.float32)
    sums = tl.full((M,), 0, tl.float32)
    for i in range(tl.cdiv(length, 256)):
        tok = i * 256 + t
        page = tl.load(TABLE + c * pages + tok // 64, tok < length, 0)
        offset = ((page * 64 + tok % 64) * 256)[:, None] + d[None, :]
        if MODE != 1:
            k = tl.load(KV + offset, tok[:, None] < length, 0.0)
            s = tl.dot(q, tl.trans(k))
            m = tl.max(tl.where(tok[None, :] < length, s, -float("inf")), 1)
            sums += tl.sum(
                tl.where(tok[None, :] < length, tl.exp2(s - m[:, None]), 0.0), 1
            )
        if MODE != 0:
            v = tl.load(KV + offset + 128, tok[:, None] < length, 0.0)
            # Deliberately independent of QK. The compound measures shared issue
            # and operand traffic without computing the attention output.
            p = ((r[:, None] + t[None, :] + i) % 7).to(tl.bfloat16)
            acc += tl.dot(p, v)
    tl.store(
        OUT + (c * M + r[:, None]) * 128 + d[None, :],
        acc + sums[:, None],
        r[:, None] < valid_rows,
    )


@triton.jit
def publish(P, SCRATCH, COUNT, splits, D: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, D)
    x = tl.load(P + row * 130 + d, d < 130, 0.0)
    tl.store(SCRATCH + row * 130 + d, x, d < 130)
    tl.atomic_add(COUNT + row // splits, 1, sem="release", scope="gpu")


def paged_inputs(ctas, length, rows):
    m = max(16, triton.next_power_of_2(rows))
    pages = triton.cdiv(length, 64)
    kw = dict(dtype=torch.bfloat16, device="cuda")
    q = torch.rand(ctas, m, 128, **kw)
    kv = torch.rand(ctas * pages, 64, 256, **kw)
    table = torch.randperm(ctas * pages, device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    def call(mode):
        paged_service[(ctas,)](
            q, kv, table, out, length, pages, rows, m, mode, num_warps=8, num_stages=1
        )

    return call
