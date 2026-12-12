"""Compact, finite varlen inputs for the exact B200 prefill backends."""

import torch
import torch.nn.functional as F


def stage(name):
    for token, key in (
        ("_flash_kda_fwd_prepare", "prepare"),
        ("_flash_kda_fwd_recurrence", "propagate"),
        ("CPDeltaRuleTPrecompute", "ut"),
        ("CPDeltaRuleMNPrecompute", "transfer"),
        ("CPDeltaRuleFixup", "fixup"),
        ("CPDeltaRulePrefill", "readout"),
        ("GatedDeltaNetChunkedKernel", "chunked"),
        ("fused_recurrent_gated_delta_rule_packed_decode_kernel", "packed"),
        ("store_cache_checkpoints_kernel", "export"),
        ("_causal_conv1d", "conv"),
        ("layer_norm_gated_fwd_kernel", "output_gate"),
    ):
        if token in name:
            return key


class Case:
    def __init__(self, family, lengths, heads, *, history=True, offsets=None, cp=None):
        self.family, self.lengths, self.h, self.cp = family, lengths, heads, cp
        self.kda = family == "kda"
        self.hk = heads if self.kda else 16
        n, h, k = sum(lengths), heads, self.hk
        self.cu = torch.tensor(
            [0, *lengths], device="cuda", dtype=torch.int32 if self.kda else torch.int64
        ).cumsum(0, dtype=torch.int32 if self.kda else torch.int64)
        bf = dict(device="cuda", dtype=torch.bfloat16)

        def vec(h):
            x = torch.empty(n, h, 128, **bf)
            x.normal_(std=0.1)
            return x

        self.q, self.k, self.v = vec(k), vec(k), vec(h)
        self.g = vec(h) if self.kda else torch.full((n, h), 0.96, device="cuda")
        self.beta = torch.full((n, h), 0.35, **bf) if self.kda else torch.full((n, h), 0.35, device="cuda")
        self.initial = torch.zeros((len(lengths), h, 128, 128), device="cuda")
        if history:
            self.initial.normal_(std=0.01)
        self.final = torch.empty_like(self.initial)
        self.out = torch.empty_like(self.v)
        if self.kda:
            import vllm._flashkda_C  # noqa: F401 - register the workspace operator
            from vllm.models.kimi_k3.nvidia.kda import _flashkda_prefill

            self.fn = _flashkda_prefill
            self.a = torch.zeros(h, device="cuda")
            self.dt = torch.zeros(h, 128, device="cuda")
            size = torch.ops._flashkda_C.get_workspace_size(n, h, len(lengths))
            self.scratch = torch.zeros(size, device="cuda", dtype=torch.uint8)
            self.ck = None if offsets is None else torch.zeros_like(self.initial)
            self.offsets = (
                None if offsets is None else torch.tensor(offsets, device="cuda", dtype=torch.int32)
            )
        else:
            from flashinfer.gdn_prefill import chunk_gated_delta_rule

            self.fn = chunk_gated_delta_rule
            self.q = F.normalize(self.q.float(), dim=-1).bfloat16()
            self.k = F.normalize(self.k.float(), dim=-1).bfloat16()

    def run(self):
        if self.kda:
            return self.fn(
                *(x.unsqueeze(0) for x in (self.q, self.k, self.v, self.g, self.beta)),
                self.a,
                self.dt,
                -5.0,
                self.initial,
                self.cu,
                self.out.unsqueeze(0),
                self.final,
                self.scratch,
                self.ck,
                self.offsets,
            )
        return self.fn(
            self.q,
            self.k,
            self.v,
            self.g,
            self.beta,
            initial_state=self.initial,
            output_final_state=True,
            cu_seqlens=self.cu,
            output=self.out,
            output_state=self.final,
            use_cp="auto" if self.cp is None else True,
            _cp_chunk_len=self.cp,
            backend="flashinfer",
        )
