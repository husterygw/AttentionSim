"""Fixed SIMT fallback for paged, ragged, split-KV and sliding-window BF16."""

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(
    Q,
    K,
    V,
    Pages,
    Req,
    Pos,
    Part,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    P: tl.constexpr,
    STRIDE: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    MODE: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    r = tl.load(Req + row)
    end = tl.load(Pos + row) + 1
    start = tl.maximum(0, end - W) if W else 0
    length = end - start
    lo = start + length * split // S
    hi = start + length * (split + 1) // S
    x = tl.arange(0, D)
    a = tl.load(Q + (row * H + head) * D + x).to(tl.float32)
    y = tl.arange(0, DV)
    acc = tl.full((DV,), 0, tl.float32)
    m = -float("inf")
    l = 0.0
    for t in range(tl.cdiv(hi - lo, BK)):
        ids = lo + t * BK + tl.arange(0, BK)
        valid = ids < hi
        page = tl.load(Pages + r * STRIDE + ids // P, mask=valid, other=0)
        ix = (page * P + ids % P) * G + head // (H // G)
        if MODE != 2:
            k = tl.load(K + ix[:, None] * D + x[None, :], mask=valid[:, None], other=0)
            score = tl.sum(k.to(tl.float32) * a[None, :], 1) * D**-0.5
        else:
            score = (ids % 17).to(tl.float32) * 0.0625
        if MODE != 1:
            score = tl.where(valid, score, -float("inf"))
            n = tl.maximum(m, tl.max(score, 0))
            alpha = tl.exp(m - n)
            weights = tl.exp(score - n)
            v = tl.load(V + ix[:, None] * DV + y[None, :], mask=valid[:, None], other=0)
            acc = acc * alpha + tl.sum(weights[:, None] * v.to(tl.float32), 0)
            l = l * alpha + tl.sum(weights, 0)
            m = n
        else:
            l += tl.sum(tl.where(valid, score, 0.0), 0)
    base = Part + ((row * H + head) * S + split) * (DV + 2)
    tl.store(base, m)
    tl.store(base + 1, l)
    tl.store(base + 2 + y, acc)


@triton.jit
def _merge(Part, O, DV: tl.constexpr, S: tl.constexpr):
    row = tl.program_id(0)
    y = tl.arange(0, DV)
    m = -float("inf")
    l = 0.0
    acc = tl.full((DV,), 0, tl.float32)
    for s in tl.static_range(S):
        base = Part + (row * S + s) * (DV + 2)
        n = tl.load(base)
        k = tl.load(base + 1)
        top = tl.maximum(m, n)
        safe = tl.where(top == -float("inf"), 0.0, top)
        a = tl.exp(m - safe)
        b = tl.exp(n - safe)
        acc = acc * a + b * tl.load(base + 2 + y)
        l = l * a + k * b
        m = top
    tl.store(O + row * DV + y, acc / l)


def prepare(p, mode=0):
    if p.dim not in (64, 128, 256) or p.value_dim not in (64, 128, 256):
        raise ValueError("SIMT fallback supports dims 64/128/256")
    page_ids = {
        s: i for i, s in enumerate(sorted({x for r in p.requests for x in r.pages}))
    }
    stride = max(len(r.pages) for r in p.requests)
    table = [
        [page_ids[id] for id in r.pages] + [0] * (stride - len(r.pages))
        for r in p.requests
    ]
    device = "cuda"
    opts = dict(device=device, dtype=torch.bfloat16)
    q = torch.randn((sum(r.query for r in p.requests), p.heads, p.dim), **opts)
    k = torch.randn((len(page_ids), p.page_size, p.kv_heads, p.dim), **opts)
    v = torch.randn((len(page_ids), p.page_size, p.kv_heads, p.value_dim), **opts)
    pages = torch.tensor(table, device=device, dtype=torch.int32)
    req = torch.tensor(
        [i for i, r in enumerate(p.requests) for _ in range(r.query)],
        device=device,
        dtype=torch.int32,
    )
    pos = torch.tensor(
        [r.past + j for r in p.requests for j in range(r.query)],
        device=device,
        dtype=torch.int32,
    )
    part = torch.empty((len(q), p.heads, p.splits, p.value_dim + 2), device=device)
    o = torch.empty((len(q), p.heads, p.value_dim), **opts)

    def partial():
        return _partial[len(q), p.heads, p.splits](
            q,
            k,
            v,
            pages,
            req,
            pos,
            part,
            p.heads,
            p.kv_heads,
            p.dim,
            p.value_dim,
            p.page_size,
            stride,
            p.window or 0,
            p.splits,
            mode,
            16,
            num_warps=4,
        )

    def merge():
        return _merge[len(q) * p.heads,](part, o, p.value_dim, p.splits, num_warps=4)

    def call():
        partial()
        merge()
        return o

    return call, partial, merge, (q, k, v, table)


def verify(p, call, tensors):
    from benchmarks.reference.dense import evaluate
    import numpy as np

    q, k, v, table = tensors
    out = call().cpu().float().numpy()
    start = 0
    for i, r in enumerate(p.requests):
        count = r.past + r.query
        keys = k[table[i][: len(r.pages)]].flatten(0, 1)[:count].cpu().float().numpy()
        vals = v[table[i][: len(r.pages)]].flatten(0, 1)[:count].cpu().float().numpy()
        want = evaluate(
            q[start : start + r.query].cpu().float().numpy(),
            keys,
            vals,
            r.past,
            p.window,
        )
        np.testing.assert_allclose(
            out[start : start + r.query], want, rtol=0.01, atol=0.004
        )
        start += r.query
