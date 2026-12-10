"""Attribute an uninstrumented graph replay using a separate labelled dispatch."""

import json
from contextlib import ExitStack
from difflib import SequenceMatcher
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from harness.collect.graph_time import sample

MODULES = {
    "input_proj": "fused_qkv_a_proj",
    "q_proj": "q_b_proj",
    "current_kv_proj": "kv_b_proj",
    "output_proj": "o_proj",
    "q_a_layernorm": "q_a_layernorm",
    "kv_a_layernorm": "kv_a_layernorm",
    "rotary_emb": "rotary_emb",
}


def diagnose(fn, op, meta):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    captured = {}
    specs = {}
    core = op.mla_attn.mla_attn

    def label(stack, obj, method, stage, primitive=False):
        original = getattr(obj, method)

        @wraps(original)
        def wrapped(*args, **kwargs):
            if primitive:
                captured[stage] = lambda: original(*args, **kwargs)
                specs[stage] = [
                    {
                        "shape": list(x.shape),
                        "stride": list(x.stride()),
                        "dtype": str(x.dtype),
                    }
                    for x in args
                    if isinstance(x, torch.Tensor)
                ]
            with record_function("mla-stage/" + stage):
                return original(*args, **kwargs)

        stack.enter_context(patch.object(obj, method, wrapped))

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with ExitStack() as stack:
            for stage, name in MODULES.items():
                label(stack, getattr(op, name), "forward", stage, True)
            label(stack, core.impl, "do_kv_cache_update", "kv_update")
            label(stack, core, "_v_up_proj", "v_up")
            label(stack, core.impl, "forward_mqa", "core")
            label(stack, core.impl, "_concat_k_nope_k_pe", "current_concat")
            if meta.prefill is not None:
                label(
                    stack,
                    meta.prefill.prefill_backend,
                    "run_prefill_new_tokens",
                    "core",
                )
            with record_function("mla-labelled"):
                fn()
                torch.cuda.synchronize()
        with record_function("mla-replay"):
            graph.replay()
            torch.cuda.synchronize()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "trace.json"
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]

    def period(name):
        e = next(e for e in events if e.get("name") == name)
        return e["ts"], e["ts"] + e["dur"]

    scopes = [
        e for e in events if e.get("name", "").startswith("mla-stage/") and "dur" in e
    ]
    cpus = {
        e["args"]["External id"]: e
        for e in events
        if e.get("cat") == "cpu_op" and "External id" in e.get("args", {})
    }

    def kernels(name):
        a, b = period(name)
        return sorted(
            (
                e
                for e in events
                if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
                and a <= e["ts"] <= b
            ),
            key=lambda e: e["ts"],
        )

    labelled, replay = kernels("mla-labelled"), kernels("mla-replay")
    if not replay or not labelled:
        raise ValueError("profiler lacks CUDA graph activity")
    names = [e["name"] for e in labelled]
    stages = []
    for e in labelled:
        cpu = cpus.get(e["args"].get("External id"))
        found = (
            []
            if cpu is None
            else [
                s
                for s in scopes
                if s["tid"] == cpu["tid"] and s["ts"] <= cpu["ts"] < s["ts"] + s["dur"]
            ]
        )
        stage = (
            min(found, key=lambda s: s["dur"])["name"].split("/", 1)[1]
            if found
            else "unmatched"
        )
        if (
            stage == "unmatched"
            and cpu
            and cpu["name"] == "aten::bmm"
            and meta.num_decodes
        ):
            stage = "q_absorb"
        stages.append(stage)
    matched = {}
    for ai, bi, n in SequenceMatcher(
        None, names, [e["name"] for e in replay], autojunk=False
    ).get_matching_blocks():
        for j in range(n):
            matched[bi + j] = stages[ai + j]
    timeline = [
        {
            "stage": matched.get(i, "unmatched"),
            "kernel": e["name"],
            "stream": e["args"].get("stream"),
            "start_us": round(e["ts"] - replay[0]["ts"], 3),
            "duration_us": e["dur"],
        }
        for i, e in enumerate(replay)
    ]
    return {
        "timeline": timeline,
        "operands": specs,
        "primitive_us": {k: sample(run) for k, run in captured.items()},
    }


def measure_primitives(fn, op):
    """Time the real submodules on captured operands, outside the forward graph."""
    calls = {}
    operands = {}

    def save(name):
        def hook(module, args):
            calls[name] = lambda: module(*args)
            operands[name] = [
                {
                    "shape": list(x.shape),
                    "stride": list(x.stride()),
                    "dtype": str(x.dtype),
                }
                for x in args
                if isinstance(x, torch.Tensor)
            ]

        return hook

    with ExitStack() as stack:
        for name in ("q_a_layernorm", "kv_a_layernorm", "rotary_emb"):
            stack.enter_context(getattr(op, name).register_forward_pre_hook(save(name)))
        fn()
    return {
        "primitive_us": {name: sample(run) for name, run in calls.items()},
        "operands": operands,
    }
