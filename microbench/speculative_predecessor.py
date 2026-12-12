"""KDA page-strided convolution immediately after TP1 input projections."""

import sys
import torch
from benchmarks.vllm.speculative import Probe, bf
from harness.collect.mla_worker_decode import kernel_timings
from torch.nn.functional import linear
from harness.native import persist


def run():
    torch.manual_seed(184)
    w = bf(49376, 7168)
    v = bf(12288, 128)
    rows = []
    for q in (1, 6, 7):
        for b in [1, 2, 7, 19, 37, 61]:
            x = Probe("kda", b, q, 96)
            dim = 36864
            n = b * q
            x.conv_state = torch.empty_strided(
                (n + 1, q + 2, dim), (x.storage.stride()[0] * 2, dim, 1), device="cuda", dtype=torch.bfloat16
            ).normal_(std=0.25)
            hidden = bf(n, 7168)

            def prep():
                z = linear(hidden, w)
                linear(z[:, 49152 : 49152 + 128], v)
                x.input = z[:, :dim]

            def operation():
                prep()
                x.conv()

            hot = kernel_timings(x.conv, launch_details=True)[-1]
            prev = kernel_timings(operation, launch_details=True)[-1]
            print(b, q, hot["us"], prev["us"], flush=True)
            rows.append(dict(b=b, q=q, hot=hot, after=prev))
    persist(sys.argv[1], rows)


if __name__ == "__main__":
    with torch.inference_mode():
        run()
