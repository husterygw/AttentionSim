"""Measure single-wave fill and gather locality separately from native attention."""

import argparse
from pathlib import Path

import torch
import pynvml

from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from microbench.dsa_pipeline import Worker, sample


def collect(binary):
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name != "NVIDIA B200" or gpu.multi_processor_count != 148:
        raise ValueError("expected 148-SM B200")
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + str(gpu.uuid))
    records = []
    for rows in (1, 20, 37, 40, 49, 60, 71, 74):
        for private in (False, True) if rows == 74 else (False,):
            w = Worker(binary, rows, not private)
            original = w.base.clone()
            for k in (384, 768, 1024, 1536, 2048) if private else (128, 1024):
                for order in ("ordered", "shuffled") if private else ("ordered",):
                    w.base.copy_(original)
                    if order == "shuffled":
                        idx = torch.randperm(k, device="cuda")
                        w.base[:, :k] = original[:, idx]
                    w.set_length(k)
                    modes = (
                        ("gather",)
                        if private
                        else ("empty", "shell", "overlap", "gather")
                    )
                    for mode in modes:
                        samples = sample(w, mode, k, None, False, "")
                        records.append(
                            dict(
                                rows=rows,
                                valid=k,
                                private=private,
                                order=order,
                                mode=mode,
                                samples_us=samples,
                                sm_clock_mhz=pynvml.nvmlDeviceGetClockInfo(
                                    handle, pynvml.NVML_CLOCK_SM
                                ),
                                memory_clock_mhz=pynvml.nvmlDeviceGetClockInfo(
                                    handle, pynvml.NVML_CLOCK_MEM
                                ),
                            )
                        )
    doc = dict(
        rows=records,
        device=gpu.name,
        uuid=str(gpu.uuid),
        binary=sha(binary),
        collector=sha(__file__),
        clock_method="NVML sampled immediately after each timing group",
    )
    return dict(doc, id=digest(doc))


def collect_fill(binary):
    records = []
    for rows in (1, 18, 37, 48, 59, 67, 73, 74, 75, 90, 111, 133, 147, 148):
        worker = Worker(binary, rows, True)
        for k in (128, 256, 384, 512, 640, 1024):
            worker.set_length(k)
            for mode in ("overlap", "empty"):
                samples = sample(worker, mode, k, None, False, "")
                records.append(dict(rows=rows, k=k, mode=mode, samples_us=samples))
    doc = dict(rows=records, binary=sha(binary))
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fill", action="store_true")
    args = parser.parse_args()
    persist(args.out, (collect_fill if args.fill else collect)(args.binary))
