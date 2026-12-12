"""Observe the V4-Flash CSA layer inside the installed default worker."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.worker_attention import batch, engine, gpu_events, launch_geometry
from harness.native import persist, sha

LAYER = "model.layers.1.attn"
SHAPES = ((1, 2), (1, 3), (1, 2046), (1, 2047), (1, 2051), (4, 1321))


class CSAWorkerAudit:
    def attention_sim_csa_layout(self):
        runner = self.model_runner
        layers = runner.compilation_config.static_forward_context
        result = {}
        for group in (group for groups in runner.attn_groups for group in groups):
            for name in group.layer_names:
                if name not in (LAYER, LAYER + ".swa_cache"):
                    continue
                cache = layers[name].kv_cache
                spec = group.kv_cache_spec
                result[name] = dict(backend=group.backend.get_name(), shape=list(cache.shape),
                                    strides=list(cache.stride()), dtype=str(cache.dtype),
                                    logical_page_tokens=spec.block_size, bytes_per_page=spec.page_size_bytes,
                                    tokens_per_state=getattr(spec, "tokens_per_state", 1))
        return result

    def attention_sim_csa_selection(self, requests):
        layer = self.model_runner.compilation_config.static_forward_context[LAYER]
        ids = layer.topk_indices_buffer[:requests]
        return ids.tolist()


def collect(out, trace_dir):
    cases = [dict(kind="v4", phase="decode", q=1, b=b, p=p, mixed=True, ratio=4) for b, p in SHAPES]
    trace_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    with engine(cases[0], cases, trace_dir, True, worker_extension_cls="microbench.v4_csa_worker.CSAWorkerAudit") as llm:
        layout, = llm.collective_rpc("attention_sim_csa_layout")
        for case in cases:
            b, p = case["b"], case["p"]
            prompts = [{"prompt_token_ids": [2 + (j + 37 * i) % 1000 for j in range(p)]} for i in range(b)]
            batch(llm, prompts, 2)
            label = f"csa-b{b}-p{p}"
            llm.start_profile(profile_prefix=label)
            try:
                batch(llm, prompts, 2)
            finally:
                llm.stop_profile()
            path, = trace_dir.glob(f"{label}*.pt.trace.json.gz")
            _, steps, partitions = gpu_events(path)
            activity, graphs = partitions[-1]
            main_positions = [i for i, e in enumerate(activity) if "flash_fwd_splitkv_mla_fp8_sparse_kernel" in e["name"]]
            if len(main_positions) != 3 or any("flash_fwd_mla_combine_kernel" in e["name"] for e in activity):
                raise ValueError("expected one direct FlashMLA core per layer in the mixed worker")
            # FlashMLA order follows the mixed layer sequence 128, 4, 0.
            # The installed Triton mapper appears as Kernel in the trace.
            main = main_positions[1]
            stream = activity[main]["args"]["stream"]
            mapper = next(e for e in reversed(activity[:main]) if e["args"].get("stream") == stream)
            launches = {
                k: dict(kernel=e["name"].split("<", 1)[0], time_us=e["dur"], launch=launch_geometry(e))
                for k, e in (("map_indices", mapper), ("main", activity[main]))
            }
            selected, = llm.collective_rpc("attention_sim_csa_selection", args=(b,))
            samples.append(dict(batch=b, past=p, schedule=steps[-1][0], graph_launches=graphs,
                                selection=selected, launches=launches, trace_sha256=sha(path)))
    body = dict(vllm="0.32.0", protocol="default_backend_worker_cuda_graph", layout=layout, samples=samples)
    persist(out, dict(body, id=digest(body)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("trace_dir", type=Path)
    a = p.parse_args()
    collect(a.out, a.trace_dir)
