"""Isolated post-conv and convolution calibration on non-panel verification lengths."""

import argparse
from pathlib import Path
import torch
import vllm
from benchmarks.vllm.speculative import Probe
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist


def collect(f):
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("Expected B200 vLLM 0.32.0")
    torch.manual_seed(878)
    h = 96 if f == "kda" else 32
    batches = (1, 2, 7, 19, 37, 61) if f == "kda" else (1, 4, 9, 13, 29, 63)
    sweep = torch.zeros(256 << 20, device="cuda", dtype=torch.uint8)
    rows = []
    for q in (1, 6, 7):
        for b in batches:
            x = Probe(f, b, q, h)
            x.conv()

            def measure(fn, cold=True):
                stats = kernel_timings(fn, (lambda: sweep.add_(1)) if cold else None, launch_details=True)
                if len(stats) != 1 + cold:
                    raise ValueError("unexpected dispatch")
                return stats[-1]

            record = dict(b=b, q=q, h=h, conv=measure(x.conv), core=measure(x.core))
            if b == batches[0]:
                record["hot"] = measure(x.core, False)
                x.accepted.fill_(q)
                record["last"] = measure(x.core)
            print(f, b, q, record["conv"]["us"], record["core"]["us"], flush=True)
            rows.append(record)
            del x
    return dict(family=f, device=gpu.name, uuid=str(gpu.uuid), vllm=vllm.__version__, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=["gdn", "kda"])
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    with torch.inference_mode():
        persist(a.out, collect(a.family))
