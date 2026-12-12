"""Native SM100 checkpoint, convolution and post-convolution probes."""

import torch
from vllm import _custom_ops as ops
from vllm.models.kimi_k3.nvidia.ops.third_party.kda.fused_recurrent import fused_recurrent_kda
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update


def bf(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.25


class Probe:
    def __init__(self, f, b, q, h):
        self.f, self.b, self.q, self.h = f, b, q, h
        self.kda = f == "kda"
        self.hk = h if self.kda else h // 2
        n = b * q
        dim = (2 * self.hk + h) * 128
        self.ids = torch.arange(1, n + 1, device="cuda", dtype=torch.int32).view(b, q)
        self.cu = torch.arange(0, n + 1, q, dtype=torch.int32, device="cuda")
        self.accepted = torch.ones(b, dtype=torch.int32, device="cuda")
        self.storage = torch.empty_strided(
            (n + 1, h, 128, 128), (h * 16384 + dim * (q + 2) // 2, 16384, 128, 1), device="cuda"
        ).normal_(std=0.01)
        self.conv_state = bf(n + 1, q + 2, dim)
        self.weight = bf(dim, 4)
        self.x = bf(n, dim + h * 128 + (h + 128 if self.kda else 0))
        self.input = self.x[:, :dim]
        self.z = self.x[:, dim : dim + h * 128].view(n, h, 128)
        self.y = torch.empty_like(self.input) if self.kda else self.input
        self.out = torch.empty_like(self.z)
        self.a = bf(n, h * 128 if self.kda else h)
        self.beta = self.x[:, -h:] if self.kda else bf(n, h)
        self.A = torch.rand(h, device="cuda")
        self.bias = bf(self.a.size(1))
        self.norm = bf(128)

    def conv(self):
        return causal_conv1d_update(
            self.input,
            self.conv_state.transpose(1, 2),
            self.weight,
            None,
            activation="silu",
            conv_state_indices=self.ids[:, 0],
            num_accepted_tokens=self.accepted,
            query_start_loc=self.cu,
            max_query_len=self.q,
            out=self.y if self.kda else None,
            validate_data=False,
        )

    def core(self):
        if self.kda:
            q, k, v = self.y.view(1, -1, 3, self.h, 128).unbind(2)
            fused_recurrent_kda(
                q,
                k,
                v,
                self.a.view_as(q),
                self.beta.unsqueeze(0),
                self.A,
                self.bias,
                -5.0,
                self.storage,
                self.cu,
                self.ids,
                self.accepted,
                self.out.unsqueeze(0),
            )
        else:
            ops.fused_gdn_decode_post_conv_mtp(
                self.y,
                self.a,
                self.beta,
                self.A,
                self.bias,
                self.ids,
                self.cu,
                self.accepted,
                self.storage,
                self.z,
                self.norm,
                self.out,
                norm_eps=1e-6,
            )
