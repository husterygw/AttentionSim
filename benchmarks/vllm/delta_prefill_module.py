"""BF16 serial projections, causal convolution, recurrent core and output gate."""

from types import SimpleNamespace
import torch
from torch.nn import functional as F
from vllm.models.kimi_k3.nvidia.kda import _flashkda_prefill
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
from vllm.model_executor.layers.mamba.ops.layernorm_gated import rms_norm_gated
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule


class Case:
    def __init__(self, family, b, q, h, hidden, past):
        self.family, self.b, self.q, self.h, self.hidden = family, b, q, h, hidden
        torch.manual_seed(415)
        bf = dict(dtype=torch.bfloat16, device="cuda")
        d = h * 128
        n = b * q
        self.x = torch.randn(n, hidden, **bf) * 0.4
        self.pad = (-(4 * d + 128 + h)) % 16
        self.w = (
            torch.randn(
                4 * d + (128 + h + self.pad if family == "kda" else 0), hidden, **bf
            )
            * hidden**-0.5
        )
        self.aux = (
            torch.randn(d, 128, **bf) * 128**-0.5
            if family == "kda"
            else torch.randn(2 * h, hidden, **bf) * hidden**-0.5
        )
        self.o = torch.randn(hidden, d, **bf) * d**-0.5
        self.weight = torch.randn(3 * d, 4, **bf) * 0.2
        self.norm = torch.linspace(0.7, 1.3, 128, **bf)
        self.conv = torch.randn(b + 1, 3, 3 * d, **bf).transpose(1, 2) * 0.1
        self.state = (
            torch.randn(b, h, 128, 128, device="cuda") * 0.01
            if past
            else torch.zeros(b, h, 128, 128, device="cuda")
        )
        self.A = torch.linspace(-0.2, 0.2, h, device="cuda")
        self.dt = torch.linspace(
            -0.12, 0.14, d if family == "kda" else h, device="cuda"
        )
        self.idx = torch.arange(1, b + 1, device="cuda", dtype=torch.int32)
        self.has = torch.full((b,), bool(past), device="cuda", dtype=torch.bool)
        cu = torch.arange(b + 1, dtype=torch.int32) * q
        self.cu = cu.cuda()
        args = compute_causal_conv1d_metadata(cu, device=torch.device("cuda"))
        self.meta = SimpleNamespace(
            **dict(
                zip(
                    ("nums_dict", "batch_ptr", "token_chunk_offset_ptr"),
                    args,
                    strict=True,
                )
            )
        )
        self.out = torch.empty(1, n, h, 128, **bf)
        self.final = torch.empty_like(self.state)
        if family == "kda":
            import vllm._flashkda_C

            self.work = torch.empty(
                torch.ops._flashkda_C.get_workspace_size(n, h, b),
                device="cuda",
                dtype=torch.uint8,
            )
        self.parts = self.project()
        self.mixed = self.convolve(self.parts[0])

    def project(self):
        h = self.h
        d = h * 128
        act = F.linear(self.x, self.w)
        if self.family == "kda":
            x, z, fa, beta, _ = act.split((3 * d, d, 128, h, self.pad), -1)
            g = F.linear(fa, self.aux).view(1, -1, h, 128)
        else:
            x, z = act.split((3 * d, d), -1)
            beta, g = F.linear(self.x, self.aux).chunk(2, -1)
        return x, z, g, beta

    def convolve(self, x):
        if self.family == "kda":
            # Three independent production prefill convolutions on Q, K, V.
            return tuple(
                causal_conv1d_fn(
                    a.T, w, None, st, self.cu, self.idx, self.has, metadata=self.meta
                ).T
                for a, w, st in zip(
                    x.chunk(3, -1),
                    self.weight.chunk(3, 0),
                    self.conv.chunk(3, 1),
                    strict=True,
                )
            )
        y = causal_conv1d_fn(
            x.T,
            self.weight,
            None,
            self.conv,
            self.cu,
            self.idx,
            self.has,
            metadata=self.meta,
        )
        return y.T.chunk(3, -1)

    def core(self, mixed, g, beta):
        b, q, h = self.b, self.q, self.h
        if self.family == "kda":
            a, k, v = (x.reshape(1, -1, h, 128) for x in mixed)
            return _flashkda_prefill(
                a,
                k,
                v,
                g,
                beta.reshape(1, -1, h),
                self.A,
                self.dt,
                -5.0,
                self.state,
                self.cu,
                self.out,
                self.final,
                self.work,
            )
        a, k, v = (x.reshape(b, q, h, 128) for x in mixed)
        decay = -self.A.exp() * F.softplus(g.float() + self.dt)
        return chunk_gated_delta_rule(
            a,
            k,
            v,
            decay.reshape(b, q, h),
            beta.sigmoid().reshape(b, q, h),
            initial_state=self.state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

    def gate(self, out, z):
        x = out.reshape(-1, self.h, 128)
        z = z.reshape_as(x)
        if self.family == "kda":
            return (F.rms_norm(x, (128,), self.norm, 1e-5) * z.sigmoid()).reshape(
                -1, self.h * 128
            )
        return rms_norm_gated(x, self.norm, None, z, eps=1e-6).reshape(-1, self.h * 128)

    def run(self):
        x, z, g, beta = self.project()
        out, _ = self.core(self.convolve(x), g, beta)
        return F.linear(self.gate(out, z), self.o)

    def verify(self):
        prior = self.conv.clone()
        x, z, g, beta = self.project()
        mixed = self.convolve(x)
        # Independently check the shifts and channelwise depthwise convolution.
        x_seq = x.reshape(self.b, self.q, -1)
        for i in {0, self.b - 1}:
            history = (
                prior[i + 1].T
                if self.has[i].item()
                else torch.zeros_like(prior[i + 1].T)
            )
            frames = torch.cat((history, x_seq[i]))
            torch.testing.assert_close(self.conv[i + 1].T, frames[-3:])
            for part, channels in enumerate(mixed):
                offset = part * self.h * 128
                for k in (0, self.h * 128 - 1):
                    values = frames[:, offset + k].double().unfold(0, 4, 1)
                    ref = F.silu((values * self.weight[offset + k].double()).sum(-1))
                    torch.testing.assert_close(
                        channels.reshape(self.b, self.q, -1)[i, :, k].double(),
                        ref,
                        atol=0.002,
                        rtol=0.012,
                    )
        out, state = self.core(mixed, g, beta)
        # Compare the first and last sequence/head including the tail token.
        b, q, h = self.b, self.q, self.h
        g = g.reshape(b, q, h, -1).double()
        beta = beta.reshape(b, q, h).double().sigmoid()
        aa, kk, vv = (m.reshape(b, q, h, 128).double() for m in mixed)
        error = 0.0
        for i in {0, b - 1}:
            for j in {0, h - 1}:
                k = F.normalize(kk[i, :, j], dim=-1)
                a = F.normalize(aa[i, :, j], dim=-1)
                if self.family == "kda":
                    decay = (
                        -5
                        * (
                            (g[i, :, j] + self.dt.view(h, 128)[j]) * self.A[j].exp()
                        ).sigmoid()
                    )
                else:
                    decay = -self.A[j].exp() * F.softplus(g[i, :, j] + self.dt[j])
                s = self.state[i, j].double()
                expected = []
                for t in range(q):
                    s = s * decay[t].exp()
                    residual = (vv[i, t, j] - s @ k[t]) * beta[i, t, j]
                    s += residual[:, None] * k[t]
                    expected.append(s @ a[t] * 128**-0.5)
                ref = torch.stack(expected)
                y = out.reshape(b, q, h, 128)[i, :, j].double()
                torch.testing.assert_close(y, ref, atol=0.001, rtol=0.07)
                torch.testing.assert_close(
                    state[i, j].double(), s, atol=0.005, rtol=0.08
                )
                error = max(error, (y - ref).abs().max().item())
        out_float = out.reshape(-1, self.h, 128).float()
        gate = z.reshape_as(out_float).float()
        eps = 1e-5 if self.family == "kda" else 1e-6
        scale = gate.sigmoid() if self.family == "kda" else F.silu(gate)
        normalized = (
            out_float
            * (out_float.square().mean(-1, keepdim=True) + eps).rsqrt()
            * self.norm.float()
        )
        ref = (normalized * scale).bfloat16().flatten(1)
        self.conv.copy_(prior)
        actual = self.run()
        expected = F.linear(ref, self.o)
        torch.testing.assert_close(actual, expected, atol=0.012, rtol=0.06)
        self.conv.copy_(prior)
        return error
