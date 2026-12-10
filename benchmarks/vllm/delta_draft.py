"""Native accepted-prefix selection and per-draft writes checked against FP64."""

from benchmarks.vllm.delta_core import DeltaCase, fused_recurrent_gated_delta_rule
from vllm.third_party.flash_linear_attention.ops.kda import fused_recurrent_kda_fwd
import torch


class Case(DeltaCase):
    def __init__(self, family, b, q, h):
        super().__init__(family, b, q, h, "recurrent")
        self.ids = torch.arange(1, 1 + b * q, device="cuda", dtype=torch.int32).view(
            b, q
        )
        self.state = torch.randn(1 + b * q, h, 128, 128, device="cuda") * 0.01
        self.saved = self.state.clone()
        self.accepted = (torch.arange(b, device="cuda", dtype=torch.int32) % q) + 1

    def run(self):
        fn = (
            fused_recurrent_kda_fwd
            if self.family == "kda"
            else fused_recurrent_gated_delta_rule
        )
        return fn(
            q=self.q,
            k=self.k,
            v=self.v,
            g=self.g,
            beta=self.beta,
            scale=128**-0.5,
            initial_state=self.state,
            ssm_state_indices=self.ids,
            num_accepted_tokens=self.accepted,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=False,
        )

    def verify(self):
        error = 0.0
        for iteration in range(2):
            before = self.state.clone()
            out, _ = self.run()
            for i in range(len(self.ids)):
                for head in sorted({0, out.shape[2] - 1}):
                    select = self.ids[i, self.accepted[i] - 1]
                    s = before[select, head].double()
                    for j, slot in enumerate(self.ids[i]):
                        k = self.k[i, j, head].double()
                        s = s * self.g[i, j, head].double().exp()
                        s += (
                            (self.v[i, j, head].double() - s @ k)
                            * self.beta[i, j, head].double()
                        )[:, None] * k
                        want = s @ self.q[i, j, head].double() * 128**-0.5
                        torch.testing.assert_close(
                            out[i, j, head].double(), want, atol=0.0006, rtol=0.045
                        )
                        native = self.state[slot, head].double()
                        torch.testing.assert_close(native, s, atol=0.001, rtol=0.01)
                        error = max(error, (native - s).abs().max().item())
            assert torch.equal(before[0], self.state[0])
            self.accepted = self.accepted % self.q.shape[1] + 1
        self.state.copy_(self.saved)
        return error
