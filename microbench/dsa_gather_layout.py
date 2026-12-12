"""Pair detached gather4 layouts with device timing and hardware read counters."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa.gather_layout import ORDERINGS, reorder
from harness.native import persist, sha
from microbench.dsa_pipeline import Worker, verify_addresses

CALIBRATION = (37, 74, 148)
LENGTHS = (896, 1536, 1920, 2048)
MODES = ("gather", "overlap")
SEED = 204311


def cases():
    return product(CALIBRATION, LENGTHS, (True, False))


def ids_for(worker, k):
    base = worker.base.cpu().numpy()
    base[:, :k] = np.sort(base[:, :k], axis=1)
    out = {}
    for order in ORDERINGS:
        padded = np.full_like(base, -1)
        padded[:, :k] = reorder(base[:, :k], order, np.random.default_rng(SEED))
        out[order] = torch.as_tensor(padded, device="cuda")
    return out


def paired_graph_samples(runs, repeats=4):
    names = tuple(runs)

    def capture(orders):
        graph = torch.cuda.CUDAGraph()
        marks = {}
        with torch.cuda.graph(graph):
            for order in orders:
                run = runs[order]
                run()
                start, stop = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
                start.record()
                for _ in range(repeats):
                    run()
                stop.record()
                marks[order] = (start, stop)
        graph.replay()
        torch.cuda.synchronize()
        return graph, marks

    graphs = [capture(names[i:] + names[:i]) for i in range(len(names))]
    samples = {order: [] for order in names}
    for i in range(15):
        graph, marks = graphs[i % len(graphs)]
        graph.replay()
        torch.cuda.synchronize()
        for order, (start, stop) in marks.items():
            samples[order].append(start.elapsed_time(stop)*1000/repeats)
    return samples


def timing(worker, mode, indices):
    def run(index):
        worker.ids = index
        worker.run(mode)

    return paired_graph_samples({order: lambda index=index: run(index) for order, index in indices.items()})


def collect(binary, *, counters=False):
    gpu = torch.cuda.get_device_properties(0)
    if (gpu.major, gpu.minor, gpu.multi_processor_count) != (10, 0, 148):
        raise ValueError("expected a B200 with 148 SMs")
    if not counters:
        verify_addresses(binary)
    rows = []
    for n, k, shared in cases():
        if counters and k not in (896, 1920):
            continue
        worker = Worker(binary, n, shared)
        worker.lengths.fill_(k)
        index = ids_for(worker, k)
        for mode in MODES:
            if counters and mode != "gather" and (n, k) not in ((74, 1920), (148, 1920)):
                continue
            for order in ORDERINGS:
                worker.ids = index[order]
                worker.check(mode, k)
            if counters:
                for order in ORDERINGS:
                    worker.ids = index[order]
                    for _ in range(8):
                        worker.run(mode)
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    worker.run(mode)
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
                    print(f"counter {n} {k} {int(shared)} {mode} {order} {gpu.uuid}", flush=True)
            else:
                samples = timing(worker, mode, index)
                rows.extend(dict(rows=n, length=k, shared=shared, mode=mode, order=order, samples_us=times)
                            for order, times in samples.items())
        if not counters:
            print(n, k, shared, flush=True)
    doc = dict(rows=rows, sku=gpu.name, uuid=str(gpu.uuid), binary=sha(binary),
               source=sha(Path(__file__).parent/"cuda/dsa/pipeline.cu"), seed=SEED)
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--counters", action="store_true")
    args = parser.parse_args()
    result = collect(args.binary, counters=args.counters)
    if not args.counters:
        persist(args.out, result)
