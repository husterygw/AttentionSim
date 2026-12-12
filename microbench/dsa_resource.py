"""Matched sparse gather controls for L2/HBM ordering and first fill."""

import argparse
from pathlib import Path

import torch

from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from microbench.dsa_pipeline import Worker, verify_addresses


def samples(run, repeats, eviction):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            run()
    for _ in range(4):
        graph.replay()
    out = []
    for _ in range(11):
        if eviction is not None:
            eviction.sum()
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        out.append(start.elapsed_time(stop)*1000/repeats)
    return out


def collect(binary):
    gpu = torch.cuda.get_device_properties(0)
    if (gpu.major, gpu.minor, gpu.multi_processor_count) != (10, 0, 148):
        raise ValueError("expected a 148-SM B200")
    verify_addresses(binary)
    evict = torch.randn(96*1024**2, device="cuda")
    rows = []
    random = torch.Generator(device="cuda").manual_seed(427139)
    for n in (39, 74, 147):
        for shared in (True, False):
            worker = Worker(binary, n, shared)
            ordered = worker.base.clone()
            for k in (128, 512, 896, 1536, 1920, 2048):
                for order in ("ordered", "shuffled"):
                    worker.base.copy_(ordered)
                    if order == "shuffled":
                        worker.base[:, :k].copy_(ordered[:, :k].gather(1, torch.rand((n, k), generator=random, device="cuda").argsort(dim=1)))
                    worker.set_length(k)
                    for mode in ("gather", "overlap"):
                        worker.check(mode, k)
                        times = samples(lambda: worker.run(mode), 12, None)
                        rows.append(dict(rows=n, length=k, order=order, shared=shared, mode=mode, cache="steady", samples_us=times))
                if shared and k in (128, 512, 2048):
                    worker.base.copy_(ordered)
                    worker.set_length(k)
                    for mode in ("gather", "compute", "overlap"):
                        for cache, eviction in (("warm", None), ("cold", evict)):
                            times = samples(lambda: worker.run(mode), 1, eviction)
                            rows.append(dict(rows=n, length=k, order="ordered", shared=shared, mode=mode, cache=cache, samples_us=times))
            print(n, shared, flush=True)
    doc = dict(rows=rows, device=gpu.name, uuid=str(gpu.uuid), sm=gpu.multi_processor_count,
               binary=sha(binary), source=sha(Path(__file__).parent/"cuda/dsa/pipeline.cu"))
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    persist(args.out, collect(args.binary))
