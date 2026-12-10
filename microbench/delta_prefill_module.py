"""Native prefill stage probes, with precomputed CPU convolution metadata."""

from argparse import ArgumentParser
from pathlib import Path
import torch
import vllm
from benchmarks.vllm.delta_prefill_module import Case
from harness.collect.graph_time import sample
from harness.native import persist


def collect(family):
    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires B200 vLLM 0.32")
    rows = []
    for h in (12, 24, 48) if family == "kda" else (16,):
        for b, q in (
            (1, 3),
            (1, 21),
            (1, 79),
            (1, 241),
            (3, 11),
            (3, 53),
            (3, 97),
            (5, 37),
            (5, 157),
        ):
            c = Case(family, b, q, h, 256, 1)
            err = c.verify()
            x, z, g, beta = c.parts
            outs, _ = c.core(c.mixed, g, beta)
            call = {
                "conv": lambda: c.convolve(x),
                "core": lambda: c.core(c.mixed, g, beta),
                "gate": lambda: c.gate(outs, z),
            }
            rows.append(
                dict(
                    b=b,
                    q=q,
                    h=h,
                    max_abs=err,
                    stages_us={k: sample(fn) for k, fn in call.items()},
                )
            )
            print(family, b, q, h, flush=True)
    return dict(
        rows=rows,
        family=family,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("family", choices=("kda", "gdn"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        persist(a.out, collect(a.family))
