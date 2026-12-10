"""Calibrate isolated prefill preprocessing and postprocessing on native operands."""

import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from attention_sim.hardware.loader import digest
from benchmarks.vllm.dsa_prefill_core import sample
from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, module
from harness.collect.mla_gated import capture, trace
from harness.native import persist


def operators(c, mode):
    calls = {}
    op = c.op
    expanded = c.main_route != "sparse_mqa"
    absorbed = not expanded or mode == "full"

    def hook(obj, attr, identify):
        original = getattr(obj, attr)

        def wrapped(*args, **kw):
            key = identify(*args, **kw) if callable(identify) else identify
            if key:
                if key in calls:
                    raise ValueError(("duplicate prefill stage", key))
                calls[key] = partial(original, *args, **kw)
            return original(*args, **kw)

        stack.enter_context(patch.object(obj, attr, wrapped))

    def cat_stage(tensors, *args, **kw):
        if (
            len(tensors) == 2
            and tensors[0].ndim == 3
            and tensors[0].shape[-2:] == (128, 128)
        ):
            return "expanded_q_concat"

    def copy_stage(dst, src, *args, **kw):
        if dst.shape == (c.b * c.n, 16384) and src.shape == dst.shape:
            return "output_copy"

    with ExitStack() as stack:
        hook(op.fused_qkv_a_proj, "forward", "input_proj")
        hook(module.native, "fused_norm_rope", "norm_rope_cache")
        fused = "fused_q_absorbed" if absorbed else "fused_q_expanded"
        hook(module.native, "fused_q", fused)
        hook(torch, "bmm", lambda *a, **kw: "v_up" if "out" in kw else "q_absorb")
        if expanded:
            hook(torch, "cat", cat_stage)
            hook(op.impl, "_concat_k_nope_k_pe", "expanded_k_concat")
            hook(torch.Tensor, "copy_", copy_stage)
        else:
            hook(module.ops, "concat_mla_q", "sparse_q_concat")
        c.forward()
    expected = {"input_proj", "norm_rope_cache", fused}
    if absorbed:
        expected.add("q_absorb")
    expected.update(
        {"expanded_q_concat", "expanded_k_concat", "output_copy"}
        if expanded
        else {"sparse_q_concat", "v_up"}
    )
    if set(calls) != expected:
        raise ValueError(("native prefill stages", expected, calls.keys()))
    return calls


def overlaps(events):
    concat = next(e for e in events if "concatmlaqkernel" in e["name"].lower())
    remap = next(e for e in events if "index_remap" in e["name"].lower())
    both = max(
        0,
        min(concat["ts"] + concat["us"], remap["ts"] + remap["us"])
        - max(concat["ts"], remap["ts"]),
    )
    return dict(
        shorter_us=min(concat["us"], remap["us"]),
        overlap_us=both,
        streams=[concat["stream"], remap["stream"]],
    )


def collect(out):
    rows = []
    timeline = []
    sparse = [
        (1, n)
        for n in (
            2,
            8,
            24,
            48,
            96,
            192,
            384,
            768,
            960,
            2112,
            2688,
            3456,
            4480,
            5888,
            7424,
            8160,
        )
    ]
    sparse += [(4, n) for n in (288, 448, 496)] + [(8, 1020), (1, 2043 + 8), (1, 4083)]
    dense = [
        (b, n) for b in (1, 2, 4, 6) for n in (1056, 1376, 1776, 2032) if b * n <= 8192
    ]
    with module.runtime() as cfg, TemporaryDirectory() as tmp:
        runner = Runner(cfg)
        for b, n in sparse + dense:
            c = Case(runner, b, n, 33871 + b + n)
            for mode in ("eager", "full") if (b, n) in dense else ("eager",):
                with c.context(mode):
                    calls = operators(c, mode)
                    stages = {s: sample(fn) for s, fn in calls.items()}
                rows.append(
                    dict(shape=[b, n], mode=mode, route=c.main_route, stages_us=stages)
                )
            if (b, n) in ((1, 96), (1, 768), (1, 2688), (8, 1020)):
                for mode in ("eager", "full"):
                    with c.context(mode):
                        native = (
                            capture(c.forward)
                            if mode == "full"
                            else SimpleNamespace(replay=c.forward)
                        )
                        timeline.append(
                            dict(
                                shape=[b, n],
                                mode=mode,
                                **overlaps(trace(native, Path(tmp))),
                            )
                        )
            print(b, n, flush=True)
    doc = dict(
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        rows=rows,
        overlap=timeline,
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    collect(p.parse_args().out)
