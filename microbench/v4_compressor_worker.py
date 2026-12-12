"""Observe the three V4.0 compressor bindings and launches in the CUDA worker."""

import argparse
import os
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.worker_attention import batch, engine, gpu_events, launch_geometry
from harness.native import persist, sha

LAYERS = {
    "hca_main": "model.layers.0.attn",
    "csa_main": "model.layers.1.attn",
    "csa_index": "model.layers.1.attn.indexer.k_cache",
}
SHAPES = ((1, 2), (1, 3), (1, 6), (1, 7), (1, 126), (1, 127), (4, 254), (4, 255))


class CompressorAudit:
    def attention_sim_compressor_layout(self):
        runner = self.model_runner
        layers = runner.compilation_config.static_forward_context
        groups = {n: g.kv_cache_spec for group in runner.attn_groups for g in group for n in g.layer_names}

        def describe(name):
            cache = layers[name].kv_cache
            spec = groups[name]
            return dict(dtype=str(cache.dtype), shape=list(cache.shape[1:]), strides=list(cache.stride()),
                        page_tokens=spec.block_size, page_bytes=spec.page_size_bytes)

        return {route: dict(state=describe((layer.removesuffix(".k_cache") + ".compressor.state_cache")),
                            cache=describe(layer)) for route, layer in LAYERS.items()}

    def attention_sim_start_compressor_metadata(self):
        from vllm.models.deepseek_v4.compressor import CompressorMetadataBuilder

        observed = self.attention_sim_compressor_metadata = []
        build = CompressorMetadataBuilder.build

        def record(builder, prefix, metadata, *args, **kwargs):
            result = build(builder, prefix, metadata, *args, **kwargs)
            if result.block_size == 8:
                seq = metadata.seq_lens_cpu_upper_bound
                observed.append(dict(visible_upper_bound=None if seq is None else seq.tolist(),
                                     query_start=metadata.query_start_loc_cpu.tolist(),
                                     c128_boundary=result.c128_boundary))
            return result

        CompressorMetadataBuilder.build = record

    def attention_sim_take_compressor_metadata(self):
        rows = list(self.attention_sim_compressor_metadata)
        self.attention_sim_compressor_metadata.clear()
        return rows


def collect(out, traces, *, metadata=False):
    rows = [dict(kind="v4", phase="decode", q=1, b=b, p=p, mixed=True, ratio=4) for b, p in SHAPES]
    traces.mkdir(parents=True, exist_ok=True)
    samples = []
    with engine(rows[0], rows, traces, True,
                worker_extension_cls="microbench.v4_compressor_worker.CompressorAudit") as llm:
        layout, = llm.collective_rpc("attention_sim_compressor_layout")
        if metadata:
            llm.collective_rpc("attention_sim_start_compressor_metadata")
        for r in rows:
            b, p = r["b"], r["p"]
            prompts = [{"prompt_token_ids": [2 + (i * 37 + j) % 1000 for j in range(p)]} for i in range(b)]
            batch(llm, prompts, 2)
            if metadata:
                llm.collective_rpc("attention_sim_take_compressor_metadata")
            label = f"compress-b{b}-p{p}"
            llm.start_profile(profile_prefix=label)
            try:
                batch(llm, prompts, 2)
            finally:
                llm.stop_profile()
            path, = traces.glob(f"{label}*.pt.trace.json.gz")
            _, steps, partitions = gpu_events(path)
            events, graphs = partitions[-1]
            clock = events[0]["ts"]
            launches = [dict(kernel=e["name"].split("<", 1)[0][:320], launch=launch_geometry(e),
                             start_us=e["ts"] - clock, duration_us=e["dur"], stream=e["args"].get("stream"))
                        for e in events if e.get("cat") == "kernel"]
            sample = dict(batch=b, past=p, schedule=steps[-1][0], graphs=graphs, launches=launches,
                          trace_sha256=sha(path))
            if metadata:
                sample["c128_metadata"], = llm.collective_rpc("attention_sim_take_compressor_metadata")
            samples.append(sample)
    doc = dict(vllm="0.32.0", layout=layout, rows=samples)
    if metadata:
        doc["breakable_cudagraph"] = os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH")
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("--metadata", action="store_true")
    a = p.parse_args()
    collect(a.out, a.traces, metadata=a.metadata)
