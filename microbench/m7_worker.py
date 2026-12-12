"""Untimed M7 witnesses on the native B200 V2 runner. Never used for calibration."""

import argparse
from pathlib import Path
from unittest.mock import patch

from benchmarks.vllm.v4_worker_module import ModuleWorker
from benchmarks.vllm.v41_replay import ReplayAudit
from harness.collect import worker_attention as worker
from harness.native import persist
from microbench.v4_worker_module import evidence, prompts, shape
from microbench.v41_compressor_worker import PublicationAudit
from microbench.v41_replay import SIZES
from microbench.v41_worker_module import case


class HCACheck(ModuleWorker):
    def hca_indices(self):
        with self._native("hca") as (layer, _, attn, _):
            meta = attn[layer.prefix]
            ids = meta.c128a_global_decode_topk_indices[0].flatten()
            n = int(meta.c128a_decode_topk_lens.flatten()[0])
            return dict(capacity=ids.numel(), visible=n, last=int(ids[n - 1]) if n else None)

    def rope_extents(self):
        return {name: self._layer(name).rotary_emb.cos_sin_cache.shape[0] for name in ("swa", "csa", "hca")}


def hca(folder):
    lengths = [126, 127, 254, 255, 65662, 65663]
    cases = [dict(shape("hca", [n]), capture_max_length=73728) for n in lengths]
    config = worker.model_config(cases[0])
    config["max_position_embeddings"] = 73728
    config["rope_scaling"]["original_max_position_embeddings"] = 73728
    results = []
    with (
        patch.object(worker, "model_config", return_value=config),
        worker.engine(
            cases[0],
            cases,
            folder,
            True,
            worker_extension_cls="microbench.m7_worker.HCACheck",
            kv_cache_bytes=16 << 30,
            max_batch_tokens=8192,
            graph_sizes=[1, 128, 8192],
        ) as llm,
    ):
        (setup,) = llm.collective_rpc("attention_sim_module_setup", args=(True,))
        (rope,) = llm.collective_rpc("rope_extents")
        print(rope, flush=True)
        if min(rope.values()) <= max(lengths):
            raise ValueError("incomplete rotary table")
        for n in lengths:
            worker.batch(llm, prompts([n]), 2)
            (indices,) = llm.collective_rpc("hca_indices")
            (result,) = llm.collective_rpc("attention_sim_hca_slot")
            result["indices"] = indices
            print(result, flush=True)
            results.append(result)
    return evidence(results, "m7_hca_publication", setup=setup, rope=rope)


class SharingCheck(ReplayAudit, PublicationAudit):
    def finite_experts(self):
        import torch

        touched = 0
        with torch.inference_mode():
            for name, weight in self.model_runner.model.named_parameters():
                if ".experts." in name or ".shared_experts." in name:
                    if "scale" in name:
                        weight.view(torch.uint8).fill_(120)
                    else:
                        weight.zero_()
                    touched += 1
        return touched

    def page_map(self, batch, meta):
        out = {}
        for name in ("c1_full", "c2_full"):
            layer = self._layers()[name]
            main = meta[layer.compressed_cache_prefix]
            index = meta[layer.indexer.k_cache.prefix]
            table = index.decode.block_table if not batch.has_prefill else index.prefill.chunks[0].block_table
            n = (int(batch.num_computed_tokens_np[0] + batch.num_scheduled_tokens[0]) + 127) // 128
            out[name] = dict(main=main.block_table[0, :n].tolist(), index=table[0, :n].tolist())
        return out

    def invalid_keys(self):
        import torch

        batch, meta, _ = self.native
        result = {}
        for name in ("c1_full", "c2_full"):
            layer = self._layers()[name]
            index = layer.indexer.k_cache
            cache = index.kv_cache
            rows = cache.shape[1]
            n = (int(batch.num_computed_tokens_np[0]) + 1) // layer.compress_ratio
            pages = meta[index.prefix].decode.block_table[0, : (n + rows - 1) // rows].long()
            data = cache[pages].flatten(1)
            raw = data[:, : rows * 128].reshape(-1, 128)[:n].view(torch.float8_e4m3fn)
            scales = data[:, rows * 128 :].contiguous().view(torch.float32).flatten()[:n]
            result[name] = dict(
                nan_k=int(torch.isnan(raw.float()).sum()), invalid_scale=int((~torch.isfinite(scales)).sum())
            )
        return result

    def watch_steps(self):
        # Snapshot native inputs and IDs while recapturing FULL decode graphs.
        # PIECEWISE prefill graphs remain untouched.
        self.attention_sim_v41_decode_setup()
        cfg = self.setup_replay()
        state = self.model_runner.model_state
        prepare = state.prepare_attn

        def pages(*args, **kwargs):
            meta = prepare(*args, **kwargs)
            batch = self.native[0]
            if batch.num_reqs == 1:
                self.steps[-1]["pages"] = self.page_map(batch, meta)
            return meta

        state.prepare_attn = pages
        import torch
        from vllm.model_executor.layers import sparse_attn_indexer

        select = sparse_attn_indexer._select_candidate_blocks
        observed = torch.empty(24576, device="cuda", dtype=torch.float32)

        def capture(logits, *args, **kwargs):
            observed[: logits.shape[1]].copy_(logits[0])
            return select(logits, *args, **kwargs)

        with patch.object(sparse_attn_indexer, "_select_candidate_blocks", capture):
            self.attention_sim_v41_sharing_capture()
        self.attention_sim_v41_arm_writes()
        manager = self.model_runner.cudagraph_manager
        replay = manager.run_fullgraph

        def run(desc):
            output = replay(desc)
            n = self.steps[-1]["past"][0] + 1
            self.steps[-1].update(
                nonfinite_logits=int((~torch.isfinite(observed[:n])).sum()),
                writes=self.attention_sim_v41_read_writes(),
                invalid=self.invalid_keys(),
                selection=self.attention_sim_v41_sharing_values(),
            )
            return output

        manager.run_fullgraph = run
        return dict(config=cfg, layout=self.attention_sim_v41_sharing_layout())

    def scratch_check(self):
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import override_forward_context, set_forward_context
        from vllm.v1.worker.workspace import current_workspace_manager

        batch, meta, inner = self.native
        cfg = self.model_runner.vllm_config
        m = batch.num_tokens_after_padding
        layers = self._layers()
        buffers = self.model_runner.model_state.replay_cudagraphs.input_buffers
        k = inner.forward_context.batch_descriptor.num_tokens
        count = inner.rows.numel()
        with (
            torch.inference_mode(),
            set_current_vllm_config(cfg),
            set_forward_context(meta, cfg, num_tokens=m, is_padding=batch.is_padding),
        ):
            torch.manual_seed(371)
            x = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda") * 0.075
            pos = batch.positions

            def run():
                ys = {}
                for role, layer in layers.items():
                    if role == "c1_full":
                        layer.forward_kv(pos, x)
                        for dst, src in zip(buffers[:2], (x, pos)):
                            torch.index_select(src, 0, inner.rows, out=dst[:count])
                    if role.startswith("c1"):
                        with override_forward_context(inner.forward_context):
                            ys[role] = layer(buffers[1][:k], buffers[0][:k])[:count]
                    else:
                        ys[role] = layer(pos, x)[: batch.num_tokens]
                return ys

            workspaces = [w for w in current_workspace_manager()._current_workspaces if w is not None]
            saved = [w.clone() for w in workspaces]
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                ys = run()
            results = {}
            for tag, pattern in (
                ("zero", 0),
                ("inherited", None),
                ("finite", 0x33),
                ("nan_bytes", 255),
                ("reset", 0),
            ):
                for w, old in zip(workspaces, saved, strict=True):
                    if pattern is None:
                        w.copy_(old)
                    else:
                        w.view(torch.uint8).fill_(pattern)
                graph.replay()
                if tag == "zero":
                    ref = {r: y.clone() for r, y in ys.items()}
                results[tag] = dict(
                    nonfinite={r: int((~torch.isfinite(y).all(-1)).sum()) for r, y in ys.items()},
                    equal={r: torch.equal(y, ref[r]) for r, y in ys.items()},
                )
            return dict(workspace_bytes=[w.nbytes for w in workspaces], results=results)


def sharing(folder):
    cfg = dict(case((2,) * 8), phase="chunk")
    rows = []
    with worker.engine(
        cfg,
        [cfg],
        folder,
        True,
        worker_extension_cls="microbench.m7_worker.SharingCheck",
        kv_cache_bytes=12 << 30,
        graph_sizes=SIZES,
        max_batch_tokens=8192,
    ) as llm:
        (setup,) = llm.collective_rpc("watch_steps")
        print(setup, flush=True)
        llm.collective_rpc("finite_weights")
        worker.batch(llm, prompts([16384]), 2)
        (control,) = llm.collective_rpc("inspect_replay")
        setup["dummy"] = control[-1]
        (setup["expert_tensors"],) = llm.collective_rpc("finite_experts")
        for lengths, hit in (
            ([4096], 0),
            ([4096], 2048),
            ([16382], 0),
            ([80, 96, 127, 128, 129, 160, 192, 256], 0),
        ):
            llm.reset_prefix_cache()
            seed = []
            if hit:
                worker.batch(llm, prompts([hit]), 1)
                (seed,) = llm.collective_rpc("inspect_replay")
            mixed = len(lengths) > 1
            worker.batch(llm, prompts(lengths), 1 if mixed else 4)
            (steps,) = llm.collective_rpc("inspect_replay")
            row = dict(lengths=lengths, hit=hit, seed=seed, steps=steps)
            if mixed:
                (row["scratch"],) = llm.collective_rpc("scratch_check")
                print(row["scratch"], flush=True)
            rows.append(row)
            print(lengths, [(s["past"], s["mode"]) for s in steps], flush=True)
    return evidence(rows, "m7_v41_sharing", **setup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("hca", "sharing"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    persist(args.folder / (args.kind + ".json"), {"hca": hca, "sharing": sharing}[args.kind](args.folder))
