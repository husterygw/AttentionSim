"""Check both cache writes and final BF16 channels using independent tensor math."""

import torch


def verify(case, run):
    op = case.op
    table = case.table.long()
    # Write poison before the same eager call or graph replay used for measurements.
    rows = sorted({0, case.n - 1, case.b * case.n - 1})
    slots = case.slots[rows]
    main = op.kv_cache.view(-1, 576)
    packed = case.cache.view(-1, 8448)
    scales = packed[:, 8192:].view(torch.float32)
    main[slots] = float("nan")
    scales[slots // 64, slots % 64] = float("nan")
    output = run()
    if list(output.shape) != [case.b * case.n, 7168]:
        raise ValueError("unexpected output dimensions")

    def rms(x):
        return x * (x.square().mean() + 1e-6).rsqrt()

    def rotate(x, cache, t, interleaved=True):
        cos, sin = cache[t].double().chunk(2)
        a, b = (x[..., ::2], x[..., 1::2]) if interleaved else x.chunk(2, dim=-1)
        l, r = a * cos - b * sin, b * cos + a * sin
        return (
            torch.stack((l, r), dim=-1).flatten(-2)
            if interleaved
            else torch.cat((l, r), dim=-1)
        )

    worst = 0.0
    w = op.kv_b_proj.weight.view(128, 256, 512).double()
    for row in rows:
        req, t = divmod(row, case.n)
        slot = case.slots[row]
        x = case.x[row].float()
        qa, kv, kpe = (
            (op.fused_qkv_a_proj.weight.float() @ x)
            .bfloat16()
            .double()
            .split((1536, 512, 64))
        )
        expected = torch.cat(
            (
                rms(kv) * op.kv_a_layernorm.weight,
                rotate(kpe, op.rotary_emb.cos_sin_cache, t),
            )
        )
        torch.testing.assert_close(
            main[slot].double(), expected, atol=0.032, rtol=0.025
        )
        ik = (op.indexer.wk_weights_proj.weight[:128].float() @ x).bfloat16().double()
        ik = (ik - ik.mean()) * (
            ik.var(unbiased=False) + 1e-6
        ).rsqrt() * op.indexer.k_norm.weight + op.indexer.k_norm.bias
        ik = torch.cat(
            (rotate(ik[:64], op.indexer_rope_emb.cos_sin_cache, t, False), ik[64:])
        )
        key = (
            packed[slot // 64, :8192]
            .view(64, 128)[slot % 64]
            .view(torch.float8_e4m3fn)
            .double()
        )
        torch.testing.assert_close(
            key * scales[slot // 64, slot % 64], ik, rtol=0.08, atol=0.018
        )
        ids = (
            torch.arange(t + 1, device="cuda")
            if case.main_route == "dense_mha"
            else case.out[row]
        )
        ids = ids[ids >= 0].long()
        if (
            ids.numel() != min(t + 1, 2048)
            or ids.unique().numel() != ids.numel()
            or (ids > t).any()
        ):
            raise ValueError("invalid causal Top-K")
        cache = main[table[req, ids // 64] * 64 + ids % 64].double()
        q = (
            (
                op.q_b_proj.weight.float()
                @ (rms(qa) * op.q_a_layernorm.weight).bfloat16().float()
            )
            .bfloat16()
            .double()
            .view(128, 192)
        )
        absorbed = torch.einsum("hp,hpl->hl", q[:, :128], w[:, :128])
        q = torch.cat(
            (absorbed, rotate(q[:, 128:], op.rotary_emb.cos_sin_cache, t)), dim=-1
        )
        latent = (q @ cache.T * op.impl.scale).softmax(-1) @ cache[:, :512]
        values = torch.einsum("hl,hpl->hp", latent, w[:, 128:])
        ref = op.o_proj.weight.float() @ values.flatten().float()
        torch.testing.assert_close(output[row].float(), ref, rtol=0.06, atol=0.037)
        worst = max(worst, (output[row].float() - ref).abs().max().item())
    return dict(rows=len(rows), channels=7168, max_abs=worst)
