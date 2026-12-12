"""Audit the V4.0 worker's bound KV layout and decode kernel launches."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.worker_attention import batch, engine, gpu_events, launch_geometry
from harness.native import persist, sha


class DecodeAudit:
    def attention_sim_v4_observe(self):
        runner = self.model_runner
        context = runner.compilation_config.static_forward_context
        layers = {}
        self._attention_sim_c128a = {}
        for group in (g for groups in runner.attn_groups for g in groups):
            for name in group.layer_names:
                if name not in ("model.layers.0.attn", "model.layers.0.attn.swa_cache"):
                    continue
                cache = context[name].kv_cache
                spec = group.kv_cache_spec
                layers[name] = dict(backend=group.backend.get_name(), shape=list(cache.shape),
                                    strides=list(cache.stride()), dtype=str(cache.dtype),
                                    logical_page_tokens=spec.block_size, bytes_per_page=spec.page_size_bytes,
                                    tokens_per_state=getattr(spec, "tokens_per_state", 1),
                                    kernel_block_size=group.kernel_block_size)
                if getattr(spec, "tokens_per_state", 1) == 128:
                    for builder in group.metadata_builders:
                        original = builder._build_c128a_metadata

                        def observe(*args, build=original, **kwargs):
                            result = build(*args, **kwargs)
                            if "c128a_global_decode_topk_indices" in result:
                                self._attention_sim_c128a = result
                            return result

                        builder._build_c128a_metadata = observe
        return layers

    def attention_sim_v4_compressed(self):
        m = self._attention_sim_c128a
        if not m:
            return None
        indices = m["c128a_global_decode_topk_indices"]
        lengths = m["c128a_decode_topk_lens"].tolist()
        return dict(width=indices.shape[-1], lengths=lengths)


def collect(variant, out, trace_dir):
    shapes = ((1, 124), (1, 130), (4, 1025)) if variant == "swa" else (
        (1, 126), (1, 127), (1, 129), (4, 1025))
    rows = [dict(kind="v4", phase="decode", b=b, q=1, p=p, ratio=128 if variant == "hca" else 0,
                 mixed=variant == "hca")
            for b, p in shapes]
    trace_dir.mkdir(parents=True, exist_ok=True)
    observed = []
    with engine(rows[0], rows, trace_dir, True,
                worker_extension_cls="microbench.v4_decode_worker.DecodeAudit") as llm:
        layout, = llm.collective_rpc("attention_sim_v4_observe")
        for case in rows:
            b, p = case["b"], case["p"]
            prompts = [{"prompt_token_ids": [2 + (j + 37 * i) % 1000 for j in range(p)]} for i in range(b)]
            batch(llm, prompts, 2)
            label = f"{variant}-{b}-{p}"
            llm.start_profile(profile_prefix=label)
            try:
                batch(llm, prompts, 2)
            finally:
                llm.stop_profile()
            paths = list(trace_dir.glob(f"{label}*.pt.trace.json.gz"))
            trace, = paths
            _, steps, partitions = gpu_events(trace)
            activity, graphs = partitions[-1]
            relevant = [dict(kernel=e["name"].split("<", 1)[0], launch=launch_geometry(e)) for e in activity
                        if any(m in e["name"] for m in ("flash_fwd_splitkv_mla_fp8_sparse_kernel",
                                                       "flash_fwd_mla_combine_kernel", "_compute_swa_indices_and_lens_kernel"))]
            compressed, = llm.collective_rpc("attention_sim_v4_compressed")
            observed.append(dict(batch=b, past=p, schedule=steps[-1][0], graph_launches=graphs,
                                 kernels=relevant, compressed=compressed, source_sha256=sha(trace)))
    body = dict(vllm="0.32.0", protocol="default_backend_worker_cuda_graph", variant=variant,
                layout=layout, rows=observed, collector=sha(__file__))
    persist(out, dict(body, id=digest(body)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=("swa", "hca"))
    p.add_argument("out", type=Path)
    p.add_argument("trace_dir", type=Path)
    a = p.parse_args()
    collect(a.variant, a.out, a.trace_dir)
