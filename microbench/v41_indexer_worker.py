"""Verify Full, Reindex and Reuse on the default V4.1 B200 worker."""

import argparse
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.worker_attention import batch, engine, gpu_events, launch_geometry
from harness.native import persist, sha
from microbench.v41_decode_resource import CORE, MAP
from microbench.v41_decode_worker import DecodeAudit

SHAPES = ((1, 511), (3, 1537), (8, 3329))
MODES = ("swa", "full", "reuse", "full", "reindex", "reuse")


class SharingAudit(DecodeAudit):
    def attention_sim_v41_sharing_layout(self):
        runner = self.model_runner
        layers = {}
        pointers = {}
        for name, layer in runner.compilation_config.static_forward_context.items():
            if not hasattr(layer, "_forward_decode_mega"):
                continue
            ratio, indexer = layer.compress_ratio, layer.indexer
            row = dict(ratio=ratio, kv_source=layer.kv_source_layer_id,
                       index_source=layer.index_source_layer_id, owns_kv=layer.is_kv_source,
                       backend=layer.backend_cls.get_name())
            if ratio:
                cache = layer._compressed_kv_cache()
                row["allocation"] = pointers.setdefault(cache.data_ptr(), len(pointers))
            if indexer is not None:
                cache = indexer.k_cache.kv_cache
                row["index"] = dict(shape=tuple(cache.shape[1:]), strides=tuple(cache.stride()),
                                    allocation=pointers.setdefault(cache.data_ptr(), len(pointers)),
                                    heads=indexer.n_head, fp4=indexer.use_fp4_kv)
            layers[name] = row
        return dict(layers=layers, topk_backend=runner.vllm_config.kernel_config.sparse_indexer_topk_backend)

    def attention_sim_v41_sharing_capture(self):
        import torch
        from vllm.config import CUDAGraphMode

        runner = self.model_runner
        snapshots = {}
        self._sharing_snapshots = snapshots

        def wrapped(name, layer, native):
            def take(q, *args, **kwargs):
                ids, blocks = snapshots[name]
                n = q.shape[0]
                ids[:n].copy_(layer.topk_indices_buffer[:n])
                if blocks is not None:
                    blocks[:n].copy_(layer.candidate_block_buffer[:n])
                return native(q, *args, **kwargs)
            return take

        for name, layer in runner.compilation_config.static_forward_context.items():
            if not hasattr(layer, "_forward_decode_mega") or not layer.compress_ratio:
                continue
            ids = layer.topk_indices_buffer
            blocks = layer.candidate_block_buffer
            snapshots[name] = (ids.new_empty(ids.shape[:2]),
                               blocks.new_empty(blocks.shape[:2]) if blocks is not None else None)
            layer._forward_decode_mega = wrapped(name, layer, layer._forward_decode_mega)
        # Preserve PIECEWISE prefill graphs. Capture the instrumented FULL
        # graphs in their own pool after the uninstrumented timings.
        manager = runner.cudagraph_manager
        self._sharing_old_graphs = manager.graphs
        manager.graphs = {}
        descs, pool = manager._capture_descs, manager.pool
        manager._capture_descs = {CUDAGraphMode.FULL: descs[CUDAGraphMode.FULL]}
        manager.pool = torch.cuda.graph_pool_handle()
        try:
            manager.capture(runner.model, runner.model_state, runner.input_buffers, runner.intermediate_tensors,
                            runner.block_tables, runner.attn_groups, runner.kv_cache_config)
        finally:
            manager._capture_descs, manager.pool = descs, pool

    def attention_sim_v41_sharing_values(self):
        batch, _, _ = self._v41_decode
        b = batch.num_reqs
        values = {}
        for name, (ids, blocks) in self._sharing_snapshots.items():
            values[name] = dict(selected=ids[:b].tolist(),
                                candidates=blocks[:b].tolist() if blocks is not None else None)
        return values


def audit_launches(events):
    result, pending = [], []
    for event in events:
        name = event["name"].split("<", 1)[0]
        if CORE in name or MAP in name or any(x in name for x in (
            "_fused_save_compress", "_indexer_k_norm", "::sm100_paged_mqa_logits",
            "cooperative_topk", "persistent_topk", "filtered_topk", "sampled_topk",
            "_block_scores_kernel", "_store_candidates_kernel", "_candidate_flags_kernel",
            "_mask_candidates_kernel", "gatherTopK",
        )):
            if name.endswith("logits_metadata"):
                continue
            pending.append(dict(kernel=name, launch=launch_geometry(event), us=event["dur"],
                                ts=event["ts"], stream=event["args"].get("stream")))
        if CORE in name:
            result.append(pending)
            pending = []
    if len(result) != len(MODES):
        raise ValueError("expected six MegaAttention launches")
    for mode, layer in zip(MODES, result, strict=True):
        names = [x["kernel"] for x in layer]
        actual = (sum("::sm100_paged_mqa_logits" in n for n in names),
                  sum("_store_candidates_kernel" in n for n in names),
                  sum("_mask_candidates_kernel" in n for n in names),
                  sum(MAP in n for n in names))
        want = (int(mode in ("full", "reindex")), int(layer is result[3]),
                int(mode == "reindex"), int(mode != "swa"))
        if actual != want:
            raise ValueError(f"wrong native dispatch for {mode}: {actual} != {want}: {names}")
    return result


def collect(out, folder):
    rows = []
    cases = [dict(kind="v41", ratio=0, v41_index_sharing=True, phase="decode", b=b, p=p, q=1,
                  capture_max_length=24576) for b, p in SHAPES]
    folder.mkdir(parents=True, exist_ok=True)

    def request(llm, case):
        b, p = case["b"], case["p"]
        prompts = [{"prompt_token_ids": [2 + (j + 37*r) % 1000 for j in range(p)]} for r in range(b)]
        batch(llm, prompts, 2)

    with engine(cases[0], cases, folder, True, kv_cache_bytes=12 << 30,
                worker_extension_cls="microbench.v41_indexer_worker.SharingAudit") as llm:
        sizes, = llm.collective_rpc("attention_sim_v41_decode_setup")
        layout, = llm.collective_rpc("attention_sim_v41_sharing_layout")
        print("layout", layout, flush=True)
        for i, case in enumerate(cases):
            request(llm, case)
            label = f"v41-sharing-{i}"
            llm.start_profile(profile_prefix=label)
            try:
                request(llm, case)
            finally:
                llm.stop_profile()
            path, = folder.glob(f"{label}*.pt.trace.json.gz")
            _, steps, partitions = gpu_events(path)
            events, graphs = partitions[-1]
            observed, = llm.collective_rpc("attention_sim_v41_decode_layout")
            if observed["past"] != [case["p"]] * case["b"] or observed["mode"] != "FULL" or graphs != 1:
                raise ValueError("expected a single FULL graph with the requested history")
            kernels = audit_launches([e for e in events if e.get("cat") == "kernel"])
            rows.append(dict(batch=case["b"], past=case["p"], graph=observed["graph"],
                             schedule=steps[-1][0], trace_sha256=sha(path), kernels=kernels))
            print("timed", case["b"], case["p"], flush=True)
        llm.collective_rpc("attention_sim_v41_sharing_capture")
        for row, case in zip(rows, cases, strict=True):
            request(llm, case)
            values, = llm.collective_rpc("attention_sim_v41_sharing_values")
            c2, c2_reuse, full, reindex, reuse = list(values.values())
            if c2["selected"] != c2_reuse["selected"] or reindex["selected"] != reuse["selected"]:
                raise ValueError("a reuse layer did not read the corresponding index version")
            for candidate, selected in zip(full["candidates"], reindex["selected"], strict=True):
                permitted = set(candidate) - {-1}
                if not permitted or any(i//8 not in permitted for i in selected if i >= 0):
                    raise ValueError("reindex selected outside the actual candidate blocks")
            row["values"] = values
            print("verified", case["b"], case["p"], flush=True)
    body = dict(protocol="v41_index_sharing_worker", vllm="0.32.0", device="NVIDIA B200",
                graph_batches=sizes, capture_max_length=cases[0]["capture_max_length"], **layout, rows=rows)
    persist(out, dict(body, id=digest(body)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("traces", type=Path)
    a = p.parse_args()
    collect(a.out, a.traces)
