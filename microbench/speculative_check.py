"""Replay actual Kimi-K3 and Qwen3.5 speculative kernels across commits."""

import argparse
from pathlib import Path
import torch
from torch.nn.functional import silu, softplus
from benchmarks.vllm.speculative import Probe
from harness.native import persist


def verify(f, q):
    b = 4
    h = 96 if f == "kda" else 32
    x = Probe(f, b, q, h)
    x.ids.copy_(x.ids.flip(1))
    zero = x.storage[0].clone()
    padding = x.conv_state[0].clone()
    init = x.conv_state[x.ids[:, 0], :3].clone()
    state = x.storage[x.ids[:, 0]].double()
    worst = dict(state=0.0, output=0.0, conv=0.0)

    def check(key, actual, expected, atol):
        torch.testing.assert_close(actual.double(), expected.double(), atol=atol, rtol=0.025)
        worst[key] = max(worst[key], (actual.double() - expected.double()).abs().max().item())

    for i in range(4):
        accepted = [1, max(1, q // 2), q, 1 + i % q]
        accepted = accepted[i:] + accepted[:i]
        x.x.normal_(std=0.25)
        x.a.normal_(std=0.25)
        tokens = torch.cat([init, x.input.view(b, q, -1)], dim=1)
        expected = silu((tokens.double().unfold(1, 4, 1) * x.weight.double()).sum(-1))
        y = x.conv()
        check("conv", y.view_as(expected), expected, 0.002)
        assert torch.equal(tokens[:, 1:], x.conv_state[x.ids[:, 0]])
        x.core()
        selected = []
        for j in range(q):
            a = x.a[j::q].double()
            beta = x.beta[j::q].double().sigmoid()
            query, key, v = y[j::q].view(b, -1, 128).double().split([x.hk, x.hk, h], dim=1)

            def norm(t):
                return (t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)).repeat_interleave(
                    h // x.hk, dim=1
                )

            query, key = norm(query), norm(key)
            if x.kda:
                gate = -5 * torch.sigmoid((a + x.bias.double()).view(b, h, 128) * x.A.double().exp()[:, None])
            else:
                gate = (-x.A.double().exp() * softplus(a + x.bias.double())).unsqueeze(-1)
            state = state * gate.exp().unsqueeze(-2)
            residual = beta[..., None] * (v - (state @ key.unsqueeze(-1)).squeeze(-1))
            state = state + residual.unsqueeze(-1) * key.unsqueeze(-2)
            value = (state @ query.unsqueeze(-1)).squeeze(-1) * 128**-0.5
            if not x.kda:
                value = (
                    value
                    * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
                    * x.norm.double()
                    * silu(x.z[j::q].double())
                )
            check("state", x.storage[x.ids[:, j]], state, 0.00025)
            check("output", x.out[j::q], value, 0.004)
            selected.append(state)
        state = torch.stack([selected[v - 1][r] for r, v in enumerate(accepted)])
        init = torch.stack([tokens[r, v : v + 3] for r, v in enumerate(accepted)])
        x.accepted.copy_(torch.tensor(accepted, device="cuda"))
        assert torch.equal(zero, x.storage[0]) and torch.equal(padding, x.conv_state[0])
    return dict(family=f, q=q, b=b, heads=h, rounds=4, max_abs=worst)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    torch.manual_seed(812)
    with torch.inference_mode():
        rows = []
        for f in ["kda", "gdn"]:
            for q in (2, 3, 4, 5, 8):
                rows.append(verify(f, q))
                print(rows[-1], flush=True)
        persist(args.out, rows)
