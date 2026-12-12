"""Non-calibration verification for accepted offsets, hot/cold and rotating state pools."""

import argparse
from math import ceil
from pathlib import Path
import torch
import vllm
from benchmarks.vllm.speculative import Probe
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist
from harness.validation.speculative import QUERIES, native_forecast


def collect():
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("wrong native runtime")
    lock = native_forecast()
    torch.manual_seed(918)
    rows = []
    sweep = torch.zeros(256 << 20, device="cuda", dtype=torch.uint8)
    for f in ["kda", "gdn"]:
        h = 96 if f == "kda" else 32
        for q in QUERIES:
            for b in (1, 3, 8, 16, 32, 64):
                x = Probe(f, b, q, h)
                x.conv()
                count = max(2, ceil(2 * gpu.L2_cache_size / (b * q * h * 65536)))
                pool = [x.storage] + [
                    torch.empty_strided(x.storage.shape, x.storage.stride(), device="cuda").normal_(std=0.01)
                    for _ in range(count - 1)
                ]

                def rotate(pool=pool, x=x):
                    for block in pool:
                        x.storage = block
                        x.core()

                samples = {}
                for mode in ("hot", "cold", "rotating", "last", "mixed"):
                    if mode == "last":
                        x.accepted.fill_(q)
                    if mode == "mixed":
                        x.accepted.copy_(torch.arange(b, device="cuda") % q + 1)
                    times = kernel_timings(
                        rotate if mode == "rotating" else x.core,
                        (lambda: sweep.add_(1)) if mode == "cold" else None,
                        launch_details=True,
                    )
                    if len(times) != (count if mode == "rotating" else 1 + int(mode == "cold")):
                        raise ValueError("bad launch")
                    samples[mode] = times[-1]["samples_us"]
                rows.append(dict(family=f, b=b, q=q, pools=count, samples=samples))
                print(f, q, b, flush=True)
                del pool, x
    return dict(device=gpu.name, vllm=vllm.__version__, forecast=lock, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with torch.inference_mode():
        persist(parser.parse_args().out, collect())
