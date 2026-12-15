"""V4.1 layout evidence outside the native worker's GPU timing events."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import vllm

from benchmarks.vllm import v41_worker_module as native
from benchmarks.vllm.v41_wave import WaveAudit
from harness.collect.worker_attention import launch_geometry


def describe(x):
    if x is None:
        return None
    ptr = x.data_ptr()
    return {
        "ptr": ptr,
        "alignment": ptr & -ptr,
        "bytes": x.numel() * x.element_size(),
        "shape": list(x.shape),
        "stride": list(x.stride()),
        "dtype": str(x.dtype),
    }


def timeline(graph):
    # Keep template parameters; the legacy worker trace deliberately strips them.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        graph.replay()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    events = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    return [
        {
            "name": e["name"],
            "launch": launch_geometry(e),
            "stream": e["args"]["stream"],
            "start_us": e["ts"] - events[0]["ts"],
            "duration_us": e["dur"],
        }
        for e in events
    ]


class LayoutAudit(WaveAudit):
    def attention_sim_layout_config(self):
        import pynvml

        cfg = self.model_runner.vllm_config
        sched = cfg.scheduler_config
        return {
            "tokens": sched.max_num_batched_tokens,
            "seqs": sched.max_num_seqs,
            "context": cfg.model_config.max_model_len,
            "tp": cfg.parallel_config.tensor_parallel_size,
            "cache": cfg.cache_config.kv_cache_memory_bytes,
            "driver": pynvml.nvmlSystemGetDriverVersion(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "vllm": vllm.__version__,
        }

    def attention_sim_layout(self, roles, trace):
        layers = self._layers()
        sample = native.sample
        check = native.check_writes
        captures = {}
        validated = None

        def remember(layer, attn, past, graph):
            nonlocal validated
            validated = graph
            return check(layer, attn, past, graph)

        def measure(op):
            nonlocal validated
            role = roles[len(captures)]
            layer = layers[role]
            fn = layer._forward_decode_mega
            ratio = layer.compress_ratio
            fixed = {
                "swa": describe(layer.swa_cache_layer.kv_cache),
                "compressed": describe(layer._compressed_kv_cache()) if ratio else None,
                "topk": describe(layer.topk_indices_buffer),
                "candidate": describe(layer.candidate_block_buffer),
            }
            buffers = []

            def observe(q, pos, meta, swa, out):
                buffers.append((describe(q), describe(out.data), describe(out.scale)))
                return fn(q, pos, meta, swa, out)

            with patch.object(layer, "_forward_decode_mega", observe):
                values = sample(op)
            if len(buffers) != 8:
                raise ValueError(f"unexpected decode call count {len(buffers)}")
            captures[role] = {
                "fixed": fixed,
                "buffers": buffers,
                "trace": timeline(validated) if trace else [],
            }
            validated = None
            return values

        with patch.object(native, "check_writes", remember), patch.object(native, "sample", measure):
            rows = self.attention_sim_wave_timing(roles)
        for role in roles:
            rows[role]["layout"] = captures[role]
        return rows
