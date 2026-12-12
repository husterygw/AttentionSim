"""Audit CSA index-cache binding and default vLLM worker launches."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.worker_attention import batch, engine, gpu_events, launch_geometry
from harness.native import persist, sha
from microbench.v4_csa_worker import CSAWorkerAudit, LAYER

SHAPES = ((1, 2), (1, 3), (1, 2046), (1, 2047), (1, 2051),
          (63, 51), (64, 51), (65, 51))


class IndexerAudit(CSAWorkerAudit):
    def attention_sim_csa_indexer_layout(self):
        runner = self.model_runner
        name = LAYER + ".indexer.k_cache"
        layer = runner.compilation_config.static_forward_context[name]
        groups = [g for group in runner.attn_groups for g in group if name in g.layer_names]
        spec = groups[0].kv_cache_spec
        cache = layer.kv_cache
        return dict(dtype=str(cache.dtype), shape=list(cache.shape), strides=list(cache.stride()),
                    page_bytes=spec.page_size_bytes, logical_page_tokens=spec.block_size,
                    tokens_per_state=spec.tokens_per_state)


def collect(out, trace_dir):
    cases = [dict(kind="v4", phase="decode", q=1, b=b, p=p, mixed=True, ratio=4) for b, p in SHAPES]
    trace_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with engine(cases[0], cases, trace_dir, True,
                worker_extension_cls="microbench.v4_csa_indexer_worker.IndexerAudit") as llm:
        layout, = llm.collective_rpc("attention_sim_csa_indexer_layout")
        for case in cases:
            b, p = case["b"], case["p"]
            prompts = [{"prompt_token_ids": [2 + (i * 37 + j) % 1000 for j in range(p)]} for i in range(b)]
            batch(llm, prompts, 2)
            label = f"csa-index-b{b}-p{p}"
            llm.start_profile(profile_prefix=label)
            try:
                batch(llm, prompts, 2)
            finally:
                llm.stop_profile()
            path, = trace_dir.glob(f"{label}*.pt.trace.json.gz")
            _, steps, partitions = gpu_events(path)
            events, graphs = partitions[-1]
            kernels = [dict(kernel=e["name"].split("<", 1)[0], launch=launch_geometry(e)) for e in events
                       if any(k in e["name"] for k in ("::sm100_paged_mqa_logits", "::sm100_paged_mqa_logits_metadata",
                                                       "cooperative_topk", "persistent_topk", "filtered_topk", "sampled_topk"))]
            ids, = llm.collective_rpc("attention_sim_csa_selection", args=(b,))
            lengths = [sum(i >= 0 for i in row) for row in ids]
            rows.append(dict(batch=b, past=p, schedule=steps[-1][0], graphs=graphs, kernels=kernels,
                             lengths=lengths, source_sha256=sha(path)))
    doc = dict(vllm="0.32.0", layout=layout, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("trace_dir", type=Path)
    a = parser.parse_args()
    collect(a.out, a.trace_dir)
