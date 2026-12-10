"""Replay the native AIConfigurator DeepSeek-V3 collector. Never fit full-forward timing."""

import argparse
import inspect
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import vllm
from collector.vllm import collect_mla_module as archive
from collector.vllm import utils

from harness.collect.graph_time import sample
from harness.native import persist, sha
from harness.suites.mla_module import SUITE
from harness.validation.mla_eval import verified


def run(row, path, lock_id, native_norm=False):
    result = dict(
        case=row,
        suite_id=lock_id,
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
        collector_sha=sha(archive.__file__),
    )
    if native_norm:
        result["norm_scenario"] = "native framework default"

    def logged(**args):
        result["backend"] = args["kernel_source"]

    original = archive.benchmark_with_power

    @contextmanager
    def bench(**kw):
        fn = kw["kernel_func"]
        layer = inspect.getclosurevars(fn).nonlocals["attn_module"].mla_attn
        if row["split"] in ("primitive", "projection_primitive"):
            inputs = {}

            def save(name):
                def hook(_, args):
                    inputs[name] = args

                return hook

            names = (
                ("q_a_layernorm", "kv_a_layernorm", "rotary_emb")
                if row["split"] == "primitive"
                else ("fused_qkv_a_proj", "q_b_proj", "o_proj", "mla_attn.kv_b_proj")
            )
            with ExitStack() as stack:
                for name in names:
                    stack.callback(
                        layer.get_submodule(name)
                        .register_forward_pre_hook(save(name))
                        .remove
                    )
                fn()
            result["primitive_us"] = {
                name: sample(
                    lambda name=name, args=args: layer.get_submodule(name)(*args)
                )
                for name, args in inputs.items()
            }
            result["graph"] = True
            yield dict(latency_ms=0, power_stats=None)
        else:
            with original(**kw) as exact:
                result.update(
                    archive_protocol_us=exact["latency_ms"] * 1000,
                    graph=exact["used_cuda_graph"],
                    samples_us=sample(fn),
                )
                if not result["graph"]:
                    raise ValueError("expected real CUDA graph")
                if row["split"] == "archive_anchor":
                    with torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CUDA,
                            torch.profiler.ProfilerActivity.CPU,
                        ]
                    ) as prof:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            fn()
                        graph.replay()
                        torch.cuda.synchronize()
                    result["kernels"] = sorted(
                        {
                            e.name
                            for e in prof.events()
                            if e.device_type == torch.autograd.DeviceType.CUDA
                        }
                    )
                yield exact

    dtype = lambda x: "bfloat16" if x == "bf16" else x
    with (
        TemporaryDirectory() as folder,
        patch.object(archive, "benchmark_with_power", bench),
        patch.object(archive, "log_perf", logged),
    ):
        with (
            patch.object(archive, "enable_engine_fused_ops", lambda: None)
            if native_norm
            else ExitStack()
        ):
            archive.run_mla_module(
                row["q"] if row["phase"] == "context" else row["p"] + 1,
                row["b"],
                row["h"],
                dtype(row["cache"]),
                dtype(row["compute"]),
                dtype(row["gemm"]),
                str(Path(folder) / row["phase"]),
                prefix_len=row["p"],
                model_path="deepseek-ai/DeepSeek-V3",
                attn_type="mla",
            )
    persist(path, result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "split",
        choices=(
            "primitive",
            "blind",
            "archive_anchor",
            "projection_primitive",
            "projection_blind",
            "deepgemm_blind",
            "release_blind",
        ),
    )
    p.add_argument("work", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--native-norm", action="store_true")
    a = p.parse_args()
    if a.native_norm and a.split != "archive_anchor":
        raise ValueError("native norm scenario is diagnostic only")
    from harness.suites.mla_projection import LOCK as ALT
    from harness.validation.mla_deepgemm import LOCK as DEEP
    from harness.validation.mla_release import LOCK as RELEASE

    lock = verified(
        RELEASE
        if a.split == "release_blind"
        else DEEP
        if a.split == "deepgemm_blind"
        else ALT
        if a.split.startswith("projection_")
        else SUITE
    )
    if "B200" not in torch.cuda.get_device_name() or not vllm.__version__.startswith(
        "0.24."
    ):
        raise ValueError("expected B200 vLLM 0.24")
    native = utils.init_distributed_environment

    def init():
        os.environ["MASTER_PORT"] = str(20880 + int(os.environ["CUDA_VISIBLE_DEVICES"]))
        return native()

    with patch.object(utils, "init_distributed_environment", init):
        for i, r in enumerate(lock["rows"]):
            if r["split"] != a.split or i % a.count != a.shard:
                continue
            path = a.work / f"{i}.json"
            if not path.exists():
                torch.manual_seed(331901 + i)
                try:
                    run(r, path, lock["id"], a.native_norm)
                except (ValueError, RuntimeError, AssertionError) as error:
                    if a.split != "release_blind":
                        raise
                    persist(
                        path,
                        dict(
                            case=r,
                            suite_id=lock["id"],
                            error=f"{type(error).__name__}: {error}",
                        ),
                    )
            print(i, r, flush=True)


if __name__ == "__main__":
    main()
