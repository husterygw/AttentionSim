"""B200 bounded replay on the V2 model runner's own prefill metadata."""

import torch

from benchmarks.vllm.v41_worker_module import ModuleAudit, fill_pages


class ReplayAudit(ModuleAudit):
    @torch.inference_mode()
    def finite_weights(self):
        self.attention_sim_v41_test_weights()
        for layer in self._layers().values():
            for name, param in layer.named_parameters():
                if "norm" in name and param.ndim == 1:
                    param.fill_(0.25)
            layer.attn_sink.zero_()
            if layer.compressor is not None:
                layer.compressor.fused_wkv_wgate.weight.normal_(0.0, 0.014)
                layer.indexer.wk.weight.normal_(0.0, 0.044)

    def setup_replay(self):
        state = self.model_runner.model_state
        prepare = state.prepare_attn
        layers = state.decoder_replay_layers
        self.steps = []
        if any(ly.rotary_emb.cos_sin_cache.shape[0] != 32768 for ly in self._layers().values()):
            raise ValueError("unexpected worker RoPE extent")

        def remember(batch, mode, *args, **kwargs):
            meta = prepare(batch, mode, *args, **kwargs)
            inner = layers.replay_batch
            self.native = (batch, meta, inner)
            n = batch.num_reqs
            self.steps.append(
                dict(
                    mode=mode.name,
                    padded=batch.num_tokens_after_padding,
                    query=batch.num_scheduled_tokens[:n].tolist(),
                    past=batch.num_computed_tokens_np[:n].tolist(),
                    start=state._replay_start[:n].tolist(),
                    kept=inner.rows.tolist() if inner else None,
                    graph=inner.forward_context.batch_descriptor.num_tokens
                    if inner and inner.run_graph
                    else None,
                )
            )
            return meta

        state.prepare_attn = remember
        return dict(
            threshold=layers.trim_threshold,
            graphs=self.model_runner.compilation_config.cudagraph_capture_sizes,
            subgraphs=state.replay_cudagraphs.compilation_config.cudagraph_capture_sizes,
            **self.attention_sim_v41_module_config(),
        )

    def inspect_replay(self, measure=False):
        steps, self.steps = self.steps, []
        if measure:
            steps[-1].update(measure_native(self, measure))
        return steps


@torch.inference_mode()
def measure_native(worker, mode):
    from contextlib import ExitStack
    from unittest.mock import patch
    from vllm.config import set_current_vllm_config
    from vllm.v1.worker.workspace import current_workspace_manager
    from vllm.forward_context import set_forward_context, override_forward_context

    batch, meta, inner = worker.native
    cfg = worker.model_runner.vllm_config
    m = batch.num_tokens_after_padding
    layers = worker._layers()
    torch.manual_seed(371)
    x = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda") * 0.075
    pos = batch.positions
    if inner:
        buffers = worker.model_runner.model_state.replay_cudagraphs.input_buffers
        inputs = [x, pos, batch.input_ids] + [
            torch.zeros_like(buf[:1]).expand(m, *buf.shape[1:]).contiguous() for buf in buffers[3:]
        ]
        k = inner.forward_context.batch_descriptor.num_tokens
        count = inner.rows.numel()
    # Check cached physical pages before and after detached attention.
    protected = []
    starts = worker.model_runner.model_state._replay_start[: batch.num_reqs].tolist()
    past = batch.num_computed_tokens_np[: batch.num_reqs].tolist()
    evidence = {}
    for role, layer in layers.items():
        metadata = inner.forward_context.attn_metadata if inner and role.startswith("c1") else meta
        swa = metadata[layer.swa_cache_layer.prefix]
        if any(past):
            table = meta[layer.swa_cache_layer.prefix].block_table
            pages = {
                int(table[i, j])
                for i, p in enumerate(past)
                if p and not starts[i]
                for j in range((p - 127) // 32, (p + 31) // 32)
            }
            fill_pages(layer.swa_cache_layer.kv_cache, pages - {0}, 512)
        row = dict(
            gather=swa.prefill_gather_lens[: batch.num_reqs].tolist(),
            writes=int((swa.slot_mapping >= 0).sum()),
        )
        if layer.compressor is not None:
            for name, key in (
                ("main", layer.compressed_cache_prefix),
                ("index", layer.indexer.k_cache.prefix),
            ):
                if any(past):
                    cache = layer.kv_cache if name == "main" else layer.indexer.k_cache.kv_cache
                    table = (
                        meta[key].block_table if name == "main" else meta[key].prefill.chunks[0].block_table
                    )
                    lengths = [(p + 128 if start else p) // 128 for p, start in zip(past, starts)]
                    history = {page for i, num in enumerate(lengths) for page in table[i, :num].tolist()}
                    fill_pages(cache, history, 256 if name == "main" else 128)
                    for i, start in enumerate(starts):
                        if start:
                            pages = table[i, : (start + 128) // 128].long()
                            protected.append((cache, pages, cache[pages].clone()))
                row[name] = int((metadata[key].slot_mapping >= 0).sum())
                row[name + "_outer"] = int((meta[key].slot_mapping >= 0).sum())
        evidence[role] = row

    def capture(trim, probe):
        marks = []

        def mark(label):
            if probe:
                ev = torch.cuda.Event(enable_timing=True, external=True)
                ev.record()
                marks.append((label, ev))

        def run(snapshots=None):
            ys = []
            mark("start")
            for role, layer in layers.items():
                if trim and role == "c1_full":
                    layer.forward_kv(pos, x)
                    mark("kv_only")
                    for dst, src in zip(buffers, inputs, strict=True):
                        torch.index_select(src, 0, inner.rows, out=dst[:count])
                    mark("gather")
                if trim and role.startswith("c1"):
                    with override_forward_context(inner.forward_context):
                        ys.append(layer(buffers[1][:k], buffers[0][:k]))
                else:
                    ys.append(layer(pos, x))
                if snapshots is not None and layer.compress_ratio:
                    n = count if trim and role.startswith("c1") else batch.num_tokens
                    snapshots[role] = layer.topk_indices_buffer[:n].clone()
                mark(role + ".output")
            if trim:
                outputs = [
                    t.new_zeros((m, *t.shape[1:])).index_copy_(0, inner.rows, t[:count])
                    for t in (buffers[-1], buffers[3])
                ]
                for t in outputs:
                    torch.empty_like(t).copy_(t)
                mark("scatter")
            return ys

        run()
        marks.clear()
        g = torch.cuda.CUDAGraph()
        with ExitStack() as stack:
            if probe:

                def wrap(fn, name):
                    def timed(*args, **kwargs):
                        mark(name)
                        return fn(*args, **kwargs)

                    return timed

                for role, layer in layers.items():
                    for method, segment in [
                        ("_sparse_indexer_and_attn", "prep"),
                        ("forward_mqa", "index"),
                        ("_o_proj", "core"),
                    ]:
                        stack.enter_context(
                            patch.object(layer, method, wrap(getattr(layer, method), role + "." + segment))
                        )
            with torch.cuda.graph(g):
                out = run()
        # Unused rows of ragged gather buffers may still contain packed
        # bytes from the model's MoE. Start detached timing from finite scratch.
        for workspace in current_workspace_manager()._current_workspaces:
            if workspace is not None:
                workspace.zero_()
        g.replay()
        checked = [y[: count if trim and i >= 3 else batch.num_tokens] for i, y in enumerate(out)]
        if not all(bool(torch.isfinite(y).all()) for y in checked):
            bad = [int((~torch.isfinite(y).all(-1)).sum()) for y in checked]
            raise ValueError(f"non-finite output rows {bad} for {past}, {batch.num_tokens}, {trim}")
        checksum = [y.float().abs().mean().item() for y in checked]
        samples, services = [], {}
        for rep in range(11):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda._sleep(1500000)
            start.record()
            g.replay()
            end.record()
            end.synchronize()
            if rep < 2:
                continue
            if probe:
                for (_, a), (name, b) in zip(marks, marks[1:]):
                    services.setdefault(name, []).append(a.elapsed_time(b) * 1000)
            else:
                samples.append(start.elapsed_time(end) * 1000)
        if not all(bool(torch.isfinite(y).all()) for y in checked):
            raise ValueError("output became nonfinite during repeated graph replay")
        if probe and (len(marks) != (28 if trim else 25) or any(len(v) != 9 for v in services.values())):
            raise ValueError("unexpected stage event count")
        if mode == "holdout" and trim == bool(inner):
            # Check selection independently of events and the measured graph.
            ids = {}
            check = torch.cuda.CUDAGraph()
            with torch.cuda.graph(check):
                run(ids)
            check.replay()
            for producer, reader in (("c2_full", "c2_reuse"), ("c1_reindex", "c1_reuse")):
                if not torch.equal(ids[producer], ids[reader]):
                    raise ValueError("Reuse changed published Top-K IDs")
            for role, buf in ids.items():
                visible = pos[inner.rows] if trim and role.startswith("c1") else pos[: batch.num_tokens]
                limit = (visible + 1) // layers[role].compress_ratio
                valid = buf >= 0
                if not torch.equal(valid.sum(1), limit.clamp_max(512)) or bool((buf >= limit[:, None]).any()):
                    raise ValueError(f"invalid Top-K selection for {role}")
                evidence[role]["selected"] = int(valid.sum())
        return dict(samples=samples, services=services, checksum=checksum)

    with (
        set_current_vllm_config(cfg),
        set_forward_context(meta, cfg, num_tokens=m, is_padding=batch.is_padding),
    ):
        native = capture(bool(inner), mode == "probe")
        control = capture(False, mode == "probe") if inner else None
    for cache, pages, snapshot in protected:
        if not torch.equal(cache[pages], snapshot):
            raise ValueError("prefix hit changed a cached main or index page")
    return dict(
        evidence=evidence,
        native=native,
        control=control,
        protected_pages=sum(len(pages) for _, pages, _ in protected),
    )
