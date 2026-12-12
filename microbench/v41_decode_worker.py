"""Witness the default V4.1 MegaAttention worker's decode launches and cache bindings."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.worker_attention import batch, engine, gpu_events, launch_geometry
from harness.native import persist, sha


class DecodeAudit:
    def attention_sim_v41_decode_setup(self):
        runner = self.model_runner
        if not self.use_v2_model_runner:
            raise ValueError("expected V2 worker")
        prepare = runner.model_state.prepare_attn
        execute = runner.cudagraph_manager.run_fullgraph
        self._v41_decode = None
        self._v41_graph = None

        def remember(input_batch, mode, *args, **kwargs):
            metadata = prepare(input_batch, mode, *args, **kwargs)
            if not input_batch.has_prefill and (input_batch.num_scheduled_tokens[:input_batch.num_reqs] == 1).all():
                self._v41_decode = (input_batch, metadata, mode)
            return metadata

        def replay(desc):
            self._v41_graph = dict(mode=desc.cg_mode.name, tokens=desc.num_tokens, requests=desc.num_reqs)
            return execute(desc)

        runner.model_state.prepare_attn = remember
        runner.cudagraph_manager.run_fullgraph = replay
        return runner.cudagraph_manager.captured_token_counts()

    def attention_sim_v41_decode_layout(self):
        batch, metadata, mode = self._v41_decode
        runner = self.model_runner
        layers = runner.compilation_config.static_forward_context
        layout = {}
        b = batch.num_reqs

        def describe(cache, size):
            return dict(shape=list(cache.shape[1:]), strides=list(cache.stride()), logical_page=size, dtype=str(cache.dtype))

        for n, layer in layers.items():
            if not hasattr(layer, "_forward_decode_mega") or not hasattr(layer, "swa_cache_layer"):
                continue
            swa = metadata[layer.swa_cache_layer.prefix]
            ratio = layer.compress_ratio
            row = dict(backend=layer.backend_cls.get_name(), swa=describe(layer.swa_cache_layer.kv_cache, swa.block_size),
                       raw_lens=swa.decode_swa_lens[:b].tolist(), graph_rows=swa.num_decode_tokens)
            if ratio:
                comp = metadata[layer.compressed_cache_prefix]
                row["compressed"] = describe(layer._compressed_kv_cache(), comp.block_size)
                ids = layer.topk_indices_buffer[:b]
                row.update(topk=ids.shape[1], selected=(ids >= 0).sum(1).tolist())
            layout[n] = dict(ratio=ratio, **row)
        return dict(mode=mode.name, past=batch.num_computed_tokens_np[:b].tolist(), graph=self._v41_graph, layers=layout)


def collect(folder):
    import torch
    import vllm

    shapes = ((1, 65), (2, 127), (3, 391), (4, 513), (7, 1279), (9, 2239), (17, 117), (32, 319))
    rows = [dict(kind="v41", ratio=0, phase="decode", b=b, p=p, q=1) for b, p in shapes]
    folder.mkdir(parents=True, exist_ok=True)
    evidence = []
    with engine(rows[0], rows, folder, True,
                worker_extension_cls="microbench.v41_decode_worker.DecodeAudit", kv_cache_bytes=8 << 30) as llm:
        sizes, = llm.collective_rpc("attention_sim_v41_decode_setup")
        for i, (b, p) in enumerate(shapes):
            prompts = [{"prompt_token_ids": [2 + (j + 37 * r) % 1000 for j in range(p)]} for r in range(b)]
            batch(llm, prompts, 2)
            label = f"v41-resource-{i}"
            llm.start_profile(profile_prefix=label)
            try:
                batch(llm, prompts, 2)
            finally:
                llm.stop_profile()
            path, = folder.glob(f"{label}*.pt.trace.json.gz")
            _, steps, partitions = gpu_events(path)
            events, graphs = partitions[-1]
            full, = llm.collective_rpc("attention_sim_v41_decode_layout")
            if full["past"] != [p] * b or full["mode"] != "FULL" or graphs != 1:
                raise ValueError(f"unexpected native graph: {b}, {p}, {full}")
            origin = events[0]["ts"]
            full.update(graphs=graphs, trace_sha256=sha(path), schedule=steps[-1][0], launches=[
                dict(kernel=e["name"].split("<", 1)[0], launch=launch_geometry(e),
                     stream=e["args"].get("stream"), start_us=e["ts"] - origin, us=e["dur"])
                for e in events if e.get("cat") == "kernel"])
            evidence.append(full)
            print(b, p, full["graph"], full["layers"], flush=True)
    body = dict(protocol="v41_mega_worker_decode", vllm=vllm.__version__, device=torch.cuda.get_device_name(),
                graph_batches=sizes, rows=evidence)
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("traces", type=Path)
    args = p.parse_args()
    persist(args.out, collect(args.traces))
