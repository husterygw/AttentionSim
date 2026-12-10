"""Compare eager DSA forward timing and a separate Kineto trace across vLLM builds."""

import argparse
import gzip
import os
import random
import statistics
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import vllm

from harness.native import persist, sha

LENGTHS = (128, 3072, 512, 8192)


def measure(fn, count, prequeue):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    if prequeue:
        torch.cuda._sleep(12_000_000)
    start.record()
    t = time.perf_counter_ns()
    for _ in range(count):
        fn()
    host_ms = (time.perf_counter_ns() - t) / 1e6 / count
    stop.record()
    torch.cuda.synchronize()
    return {"device_ms": start.elapsed_time(stop) / count, "host_ms": host_ms}


def trace(fn, layer, out, tagged):
    """Retain unmodified Kineto timestamps (including cross-stream overlap)."""
    with ExitStack() as st:
        if tagged:
            # Annotate eager module boundaries on the CPU. Standard operator scopes
            # in the trace identify index, remap and attention inside fused modules.
            for name, m in layer.named_modules():
                if name:

                    def enter(mod, args, name=name):
                        ctx = torch.profiler.record_function("dsa.module/" + name)
                        ctx.__enter__()
                        contexts.setdefault(mod, []).append(ctx)

                    def leave(mod, args, result):
                        contexts[mod].pop().__exit__(None, None, None)

                    st.callback(m.register_forward_pre_hook(enter).remove)
                    st.callback(m.register_forward_hook(leave).remove)
        contexts = {}
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            with torch.profiler.record_function("dsa.forward"):
                fn()
            torch.cuda.synchronize()
    tmp = out.with_suffix("")
    prof.export_chrome_trace(str(tmp))
    with gzip.open(out, "wb") as dest:
        dest.write(tmp.read_bytes())
    tmp.unlink()


def test_forward(fn, layer, n, folder):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    rng = random.Random(720 + n)
    modes = [("local", 1, True), ("loop", 6, False)]
    samples = {name: [] for name, _, _ in modes}
    for _ in range(7):
        rng.shuffle(modes)
        for name, count, prequeue in modes:
            samples[name].append(measure(fn, count, prequeue))
    for tagged in (False, True):
        trace(
            fn, layer, folder / f"{n}-{'tagged' if tagged else 'plain'}.json.gz", tagged
        )
    result = {
        "n": n,
        "samples": samples,
        "device": torch.cuda.get_device_name(),
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "cuda": torch.version.cuda,
        "inference": torch.is_inference_mode_enabled(),
        "grad": torch.is_grad_enabled(),
        "layer": type(layer).__name__,
        "driver_clock": subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                os.environ["CUDA_VISIBLE_DEVICES"],
                "--query-gpu=driver_version,clocks.sm,clocks.mem",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
    }
    print(
        n,
        {
            k: round(statistics.median(v["device_ms"] for v in vs), 3)
            for k, vs in samples.items()
        },
        flush=True,
    )
    return result


def replay_archive(n, folder):
    from collector.vllm import collect_mla_module as archive

    original = archive.benchmark_with_power
    result = {}

    @contextmanager
    def benchmark(**kw):
        assert not kw["use_cuda_graph"] and kw["num_runs"] == 6 and kw["repeat_n"] == 1
        with original(**kw) as exact:
            fn = kw["kernel_func"]
            layer = dict(
                zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__))
            )["attn_module"]
            result.update(test_forward(fn, layer, n, folder))
            result["collector_file_sha256"] = sha(archive.__file__)
            result["archive_helper_ms"] = exact["latency_ms"]
            yield exact

    with patch.object(archive, "benchmark_with_power", benchmark):
        archive.run_mla_module(
            n,
            1,
            128,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            str(folder / "dsa_context_module_perf.txt"),
            model_path="deepseek-ai/DeepSeek-V3.2",
            attn_type="dsa",
        )
    return result


def replay_local(n, folder, aligned):
    from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, module

    original_layer = module.layer
    weight_process = module.native.DeepseekV32Attention.process_weights_after_loading

    def initialize(layer, *args, **kw):
        for name, t in list(layer.named_parameters()) + list(layer.named_buffers()):
            if not t.is_meta:
                if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.uint8):
                    t.zero_()
                else:
                    t.fill_(
                        0.5 if t.dtype == torch.float32 and "scale" in name else 0.01
                    )
        return weight_process(layer, *args, **kw)

    with module.runtime() as cfg, ExitStack() as st:
        if aligned:
            st.enter_context(torch.inference_mode(False))
            with (
                torch.no_grad(),
                patch.object(
                    module.native.DeepseekV32Attention,
                    "process_weights_after_loading",
                    initialize,
                ),
                patch.object(
                    module,
                    "layer",
                    lambda cfg, token_capacity: original_layer(cfg, 131072),
                ),
            ):
                runner = Runner(cfg)
            with patch.object(torch, "randperm", lambda n, **kw: torch.arange(n, **kw)):
                c = Case(runner, 1, n, 41988 + n)
            c.x.fill_(0.01)
            c.cache = torch.zeros(8192, 64, 132, dtype=torch.uint8, device="cuda")
            c.op.indexer.k_cache.bind_kv_cache(c.cache.unsqueeze(1))
            c.op.bind_kv_cache(torch.zeros(8192, 1, 64, 576, **module.OPTS))
        else:
            c = Case(Runner(cfg), 1, n, 41988 + n)
        with c.context("eager"):
            assert c.main_route == "sparse_mqa"
            assert torch.isfinite(c.forward()).all().item()
            return test_forward(c.forward, c.op, n, folder)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("archive024", "local032", "aligned032"))
    ap.add_argument("folder", type=Path)
    ap.add_argument("--lengths", nargs="+", type=int, default=LENGTHS)
    args = ap.parse_args()
    expected = "0.24.0" if args.mode == "archive024" else "0.32.0"
    if (
        vllm.__version__.split("+")[0] != expected
        or "B200" not in torch.cuda.get_device_name()
    ):
        raise ValueError("unexpected runtime or GPU")
    args.folder.mkdir(exist_ok=True, parents=True)
    for n in args.lengths:
        out = args.folder / f"{n}.json"
        if not out.exists():
            result = (
                replay_archive(n, args.folder)
                if args.mode == "archive024"
                else replay_local(n, args.folder, args.mode == "aligned032")
            )
            persist(out, result)
