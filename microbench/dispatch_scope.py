"""Measure fixed CUDA event/graph timing costs with a one-instruction sleep kernel."""
from pathlib import Path
import argparse
from statistics import median

import torch
from harness.native import persist


def measure(count, graph):
    def enqueue():
        for _ in range(count):
            torch.cuda._sleep(1)
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            enqueue()
        run = captured.replay
    else:
        run = enqueue
    run()
    samples = []
    for _ in range(25):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda._sleep(12000000 if not graph else 2000000)
        start.record()
        run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)
    return samples


def collect():
    if torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("requires the B200 timing environment")
    return {"device":torch.cuda.get_device_name(), "torch":torch.__version__,
            "uuid":str(torch.cuda.get_device_properties(0).uuid),
            "samples_us":{mode:{str(k):measure(k, mode=="graph") for k in (1,2,8,32)}
                          for mode in ("graph","eager")}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    persist(parser.parse_args().out,collect())
