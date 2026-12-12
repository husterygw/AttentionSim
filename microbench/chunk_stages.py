"""Measure one isolated graph node at a time, never the full chunk operation."""

import argparse
from pathlib import Path
from statistics import median

import torch
import vllm
from cuda.bindings import runtime as rt, driver as drv

from benchmarks.vllm.chunk_resource import Case, stage
from harness.native import persist


def checked(result):
    status, *values = result
    if int(status):
        raise RuntimeError(status)
    return values[0] if values else None


def isolate(case):
    # Materialize matching scratch and inputs once, outside measurement.
    case.run()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        case.run()
    graph.instantiate()
    graph.replay()
    torch.cuda.synchronize()
    handle = graph.raw_cuda_graph()
    _, _, n = rt.cudaGraphGetNodes(handle, numNodes=0)
    nodes = checked(rt.cudaGraphGetNodes(handle, numNodes=n))
    keys = []
    for node in nodes:
        params = checked(drv.cuGraphKernelNodeGetParams(drv.CUgraphNode(init_value=int(node))))
        name = checked(drv.cuFuncGetName(params.func))
        keys.append(stage(str(name)))
    expected = ["prepare", "propagate"] if case.kda else ["ut", "transfer", "fixup", "readout"]
    if sorted(k for k in keys if k) != sorted(expected):
        raise ValueError(keys)
    samples = {}
    for key in expected:
        for node, label in zip(nodes, keys, strict=True):
            checked(rt.cudaGraphNodeSetEnabled(graph.raw_cuda_graph_exec(), node, int(label == key)))
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for _ in range(7):
                graph.replay()
            torch.cuda.synchronize()
        events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        if len(events) != 7 or any(stage(e.name) != key for e in events):
            raise ValueError([e.name[:120] for e in events])
        values = [e.device_time_total for e in events]
        samples[key] = values
    return samples


def collect(family):
    if vllm.__version__ != "0.32.0" or torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("expected local vLLM 0.32 B200")
    rows = []
    if family == "kda":
        cases = [(1, h, t * 16, None) for h in (48, 96) for t in (1, 5, 13, 33, 65, 129)]
        cases += [(b, 48, t * 16, None) for b in (4, 6, 12, 24) for t in (1, 5, 33, 65)]
        cases += [(1, h, 64 + r, None) for h in (48, 96) for r in (0, 1, 4, 8, 12, 15)]
    else:
        cases = [
            (1, 32, steps * 64 * segments, steps * 64) for steps in (1, 3, 7, 15) for segments in (1, 2, 4, 8)
        ]
        cases += [(b, 32, t * 64, 64 * t) for b in (2, 3, 4) for t in (1, 7, 15)]
    for b, h, q, cp in cases:
        case = Case(family, [q] * b, h, cp=cp)
        samples = isolate(case)
        row = dict(
            b=b, h=h, q=q, cp=cp, samples=samples, workspace_bytes=case.scratch.numel() if case.kda else None
        )
        print(
            b,
            h,
            q,
            cp,
            {k: round(median(v), 3) for k, v in samples.items()},
            row["workspace_bytes"],
            flush=True,
        )
        rows.append(row)
    return dict(device=torch.cuda.get_device_name(), vllm=vllm.__version__, family=family, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("kda", "gdn"))
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        persist(a.output, collect(a.family))
