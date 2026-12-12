"""Layout and state reads following actual TP1 input projections."""

import argparse
from pathlib import Path
import torch
from torch.nn.functional import linear
from harness.native import persist
from attention_sim.paths.delta.projection import WEIGHTS
from microbench.delta_module import measure


def collect():
    from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states

    bf = dict(device="cuda", dtype=torch.bfloat16)
    rows = []
    for f in ("kda", "gdn"):
        (n, k), (width, rank), _ = WEIGHTS[f].values()
        w = torch.randn(n, k, **bf) * 0.01
        v = torch.randn(width, rank, **bf) * 0.01
        heads = 96 if f == "kda" else 32
        stride = 1628160 if f == "kda" else 536576
        slots = torch.empty_strided((9, heads, 128, 128), (stride, 16384, 128, 1), device="cuda").normal_()
        for b in (1, 4, 8):
            table = torch.arange(b, 0, -1, dtype=torch.int32, device="cuda")
            has = torch.ones(b, device="cuda", dtype=torch.bool)
            for m in (32, 640, 3072):
                x = torch.randn(m, k, **bf)

                def project():
                    z = linear(x, w)
                    linear(z[:, 49152 : 49152 + rank] if f == "kda" else x, v)
                    return z

                z = project()

                def read():
                    if f == "kda":
                        return gather_initial_states(slots, table, has)
                    out = slots[table]
                    out[~has] = 0
                    return out

                torch.testing.assert_close(read(), slots[table])

                def combined():
                    project()
                    read()

                hot = measure(read)
                chain = measure(combined)
                after = chain[-len(hot) :]
                if [e["name"] for e in after] != [e["name"] for e in hot]:
                    raise ValueError("state dispatch mismatch")
                rows.append(dict(family=f, b=b, m=m, hot=hot, after=after))
    beta = []
    for m in (16, 128, 1024, 4096, 8192):
        z = torch.empty_strided((m, 96), (49376, 1), **bf).normal_()
        beta.append(dict(n=m, layout=measure(lambda: z.T.contiguous())))
    return dict(beta=beta, states=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    if torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("expected B200")
    with torch.inference_mode():
        torch.manual_seed(722)
        persist(parser.parse_args().out, collect())
