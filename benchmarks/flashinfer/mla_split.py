"""Observe FA4 device stages and the exact metadata passed between launches."""

import json
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from vllm.vllm_flash_attn.cute import interface


def capture(run):
    """Keep the production call arguments for isolated replay of the two leaf kernels."""
    saved = {}
    prepare, combine = (
        interface._get_scheduler_metadata,
        interface._flash_attn_fwd_combine,
    )

    @wraps(prepare)
    def prepare_call(*args, **kwargs):
        meta = prepare(*args, **kwargs)
        saved["active"] = meta.num_splits_dynamic_ptr
        saved["reserved"] = kwargs["num_splits"]
        saved["prepare"] = lambda: prepare(*args, **kwargs)
        return meta

    @wraps(combine)
    def combine_call(*args, **kwargs):
        saved["combine"] = lambda: combine(*args, **kwargs)
        saved["partials"] = args[:3]
        return combine(*args, **kwargs)

    with (
        patch.object(interface, "_get_scheduler_metadata", prepare_call),
        patch.object(interface, "_flash_attn_fwd_combine", combine_call),
    ):
        output = run()
    saved["active"] = saved["active"].tolist()
    return output, saved


def trace(run, repetitions=7):
    """Device kernels in warmed graph replays; CUDA events time the core separately."""
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    with TemporaryDirectory() as tmp:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            for _ in range(repetitions):
                graph.replay()
            torch.cuda.synchronize()
        path = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(path))
        events = sorted(
            (
                e
                for e in json.loads(path.read_text())["traceEvents"]
                if e.get("cat") == "kernel"
            ),
            key=lambda e: e["ts"],
        )
    stages = {}
    for event in events:
        name = event["name"]
        stage = next(
            (
                stage
                for marker, stage in (
                    ("FlashPrepareScheduler", "prepare"),
                    ("FlashAttentionForwardSm100", "forward"),
                    ("FlashAttentionForwardCombine", "combine"),
                )
                if marker.lower() in name.lower()
            ),
            None,
        )
        if not stage:
            raise ValueError(f"unexpected kernel {name}")
        item = stages.setdefault(
            stage, dict(name=name, grid=event["args"]["grid"], samples_us=[])
        )
        item["samples_us"].append(event["dur"])
    if not stages or any(len(s["samples_us"]) != repetitions for s in stages.values()):
        raise ValueError("incomplete CUDA trace")
    return stages
