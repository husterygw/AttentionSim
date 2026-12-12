"""Use vLLM 0.32 worker layers, metadata and bound cache pages for decode probes."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch

from harness.collect.graph_time import sample


def record_bytes(cache, block_table, row, record):
    entries, width = cache.shape[1:]
    block, offset = divmod(record, entries)
    page = int(block_table[row, block])
    raw = cache[page].flatten()
    data = {584: 576, 132: 128}[width]
    scale = width - data
    base = entries * data + offset * scale
    return page, raw[offset * data:(offset + 1) * data], raw[base:base + scale]


class ModuleWorker:
    def attention_sim_module_setup(self, audit=False):
        import inspect

        runner = self.model_runner
        if not self.use_v2_model_runner:
            raise ValueError("V4.0 module probes require the native V2 runner")
        self._attention_sim_last = None
        self._attention_sim_runtime = None
        self._attention_sim_slot_check = None
        prepare = runner.model_state.prepare_attn
        execute = runner.cudagraph_manager.run_fullgraph

        def remember(batch, mode, *args, **kwargs):
            attn = prepare(batch, mode, *args, **kwargs)
            self._attention_sim_last = None
            if not batch.has_prefill and (batch.num_scheduled_tokens[:batch.num_reqs] == 1).all():
                self._attention_sim_last = (batch, attn, mode)
            return attn

        def run(desc):
            self._attention_sim_runtime = dict(mode=desc.cg_mode.name, tokens=desc.num_tokens,
                                               reqs=desc.num_reqs, uniform=desc.uniform_token_count)
            current = self._attention_sim_last
            if not audit or current is None:
                return execute(desc)
            batch, attn, _ = current
            layer = self._layer("hca")
            past = batch.num_computed_tokens_np[:batch.num_reqs].tolist()
            meta = attn[layer.prefix]
            boundary = attn[layer.compressor.state_cache.prefix].c128_boundary
            slots = meta.slot_mapping[:len(past)].tolist()
            records = [record_bytes(layer.kv_cache, meta.block_table, row, p // 128)
                       for row, p in enumerate(past)]
            # Observe the unpublished slot from two known, finite byte patterns.
            for _, payload, scale in records:
                payload.fill_(0x25)
                scale.fill_(0x40)
            out = execute(desc)
            changed = [int((payload != 0x25).sum()) + int((scale != 0x40).sum())
                       for _, payload, scale in records]
            self._attention_sim_slot_check = dict(past=past, c128_boundary=boundary, slots=slots,
                                                 pages=[e[0] for e in records], changed_bytes=changed)
            return out

        runner.model_state.prepare_attn = remember
        runner.cudagraph_manager.run_fullgraph = run
        from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
        source = inspect.getsource(CudaGraphManager.capture)
        return dict(capture_sizes=runner.cudagraph_manager.captured_token_counts(),
                    full_capture_context_is_none="forward_fn(CUDAGraphMode.NONE)" in source.split("torch.cuda.graph(", 1)[1],
                    runner=type(runner).__module__)

    def _layer(self, variant):
        ratio = {"swa": 1, "csa": 4, "hca": 128}[variant]
        layers = self.model_runner.compilation_config.static_forward_context
        layer, = (x for x in layers.values() if hasattr(x, "fused_wqa_wkv") and x.compress_ratio == ratio)
        return layer

    @contextmanager
    def _native(self, variant):
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context

        batch, attn, mode = self._attention_sim_last
        layer, cfg = self._layer(variant), self.model_runner.vllm_config
        tokens = batch.num_tokens_after_padding
        with torch.inference_mode(), set_current_vllm_config(cfg), set_forward_context(
                attn, cfg, num_tokens=tokens, is_padding=batch.is_padding):
            yield layer, batch, attn, mode

    def attention_sim_hca_slot(self):
        with self._native("hca") as (layer, batch, attn, mode):
            data = self._attention_sim_slot_check
            meta = attn[layer.prefix]
            records = [record_bytes(layer.kv_cache, meta.block_table, i, p // 128)
                       for i, p in enumerate(data["past"])]
            before = [(a.clone(), b.clone()) for _, a, b in records]
            projection = torch.randn((batch.num_tokens_after_padding, 2 * layer.head_dim),
                                     device="cuda", dtype=torch.float32)
            layer.compressor(projection, batch.positions, layer.rotary_emb)
            changed = [int((a != expect_a).sum()) + int((b != expect_b).sum())
                       for (_, a, b), (expect_a, expect_b) in zip(records, before, strict=True)]
            return dict(data, replay=self._attention_sim_runtime, native_mode=mode.name, native_changed_bytes=changed)

    def attention_sim_module_stage_probe(self, variant):
        from statistics import median

        with self._native(variant) as (layer, batch, _, mode):
            m, b = batch.num_tokens_after_padding, batch.num_reqs
            past = batch.num_computed_tokens_np[:b].tolist()
            torch.manual_seed(449 + b)
            hidden = torch.randn((m, layer.hidden_size), dtype=torch.bfloat16, device="cuda") * .2
            layer(batch.positions, hidden)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(8):
                    layer(batch.positions, hidden)
            for _ in range(4):
                graph.replay()
            torch.cuda.synchronize()
            all_events = profile_graph(graph)
            if len(all_events) % 24:
                raise ValueError("incomplete native stage probe")
            width = len(all_events) // 24
            measured = {}
            for start in range(width, len(all_events), width):
                partition = all_events[start:start + width]
                for stage, us in stage_spans(variant, partition).items():
                    measured.setdefault(stage, []).append(us)
            return dict(past=past, graph_batch=m, mode=mode.name, stages_us={k: median(v) for k, v in measured.items()},
                        samples_us=measured)

    def attention_sim_native_module(self, variant, *, probe=False, trace=False):
        from harness.collect.mla_worker_decode import kernel_timings
        with self._native(variant) as (layer, batch, attn, mode):
            m, b = batch.num_tokens_after_padding, batch.num_reqs
            past = batch.num_computed_tokens_np[:b].tolist()
            torch.manual_seed(771 + b)
            hidden = torch.randn((m, layer.hidden_size), dtype=torch.bfloat16, device="cuda") * .2
            positions = batch.positions
            graph = torch.cuda.CUDAGraph()

            def run():
                return layer(positions, hidden)

            run()  # initialize native metadata and workspaces
            leaves = {}
            with self._tape(layer, hidden, leaves) if probe else ExitStack():
                with torch.cuda.graph(graph):
                    output = run()
            graph.replay()
            if not bool(torch.isfinite(output[:b]).all()):
                raise ValueError("nonfinite native layer output")
            first = output[:b].clone()
            graph.replay()
            torch.testing.assert_close(output[:b], first, atol=.005, rtol=.015)
            swa = layer.swa_cache_layer
            records = [(swa.kv_cache, attn[swa.prefix], i) for i in range(b)]
            if variant == "csa":
                index_cache = layer.indexer.k_cache
                for i, p in enumerate(past):
                    if (p + 1) % 4 == 0:
                        records += [(owner.kv_cache, attn[owner.prefix], i)
                                    for owner in (layer, index_cache)]
            # The slot mapping is in physical row units for each owner.
            rows = []
            for cache, md, i in records:
                entries, width = cache.shape[1:]
                slot = int(md.slot_mapping[i])
                if slot < 0:
                    raise ValueError("missing an active decode write slot")
                page, offset = divmod(slot, entries)
                raw = cache[page].flatten()
                size, scales = (576, 8) if width == 584 else (128, 4)
                base = size * entries + offset * scales
                rows += [raw[size * offset:size * (offset + 1)], raw[base:base + scales]]
            expected = [part.clone() for part in rows]
            for part in rows:
                part.zero_()
            graph.replay()
            for part, saved in zip(rows, expected, strict=True):
                torch.testing.assert_close(part, saved, atol=0, rtol=0)
            torch.testing.assert_close(output[:b], first, atol=.005, rtol=.015)

            evidence = dict(past=past, graph_batch=m, mode=mode.name, runtime=self._attention_sim_runtime,
                            committed_cache_records=len(rows)//2, finite=True)
            if probe:
                evidence["leaves"] = {}
                evidence["parallel_us"] = {}
                for name, op in leaves.items():
                    if name == "input_parallel":
                        evidence["parallel_us"][name] = sample(op)
                    elif name == "prepare_parallel":
                        with patch.object(layer, "_sparse_indexer_and_attn", lambda *args, **kw: None):
                            evidence["parallel_us"][name] = sample(op)
                    else:
                        taps = kernel_timings(op, launch_details=True)
                        evidence["leaves"][name] = [dict(kernel=x["kernel"].split("<", 1)[0],
                                                         launch=x["launch"], us=x["us"]) for x in taps]
            else:
                evidence["samples_us"] = sample(run)
            if trace:
                gpu = profile_graph(graph)
                if len(gpu) % 3:
                    raise ValueError("incomplete native layer replays")
                evidence["launches"] = gpu[len(gpu)*2//3:]
            return evidence

    @contextmanager
    def _tape(self, layer, hidden, leaves):
        from vllm.models.deepseek_v4 import attention
        from vllm.models.deepseek_v4.nvidia.ops import o_proj

        def capture(name, fn):
            def record(*args, **kwargs):
                leaves[name] = partial(fn, *args, **kwargs)
                return fn(*args, **kwargs)
            return record

        with ExitStack() as stack:
            fields = [(layer.fused_wqa_wkv, "forward", "input_qkv"),
                      (layer.wq_b, "forward", "query_projection"),
                      (layer.wo_b, "forward", "output_projection"),
                      (attention, "fused_q_kv_rmsnorm", "rmsnorm"),
                      (layer, "_fused_qnorm_rope_kv_insert", "window_update"),
                      (o_proj, "fused_inv_rope_fp8_quant", "inverse_rope"),
                      (o_proj, "fp8_einsum", "grouped_projection")]
            if layer.indexer is not None:
                idx = layer.indexer
                fields.extend(((idx.wq_b, "forward", "index_query"),
                               (idx.weights_proj, "forward", "index_weight"),
                               (attention, "fused_indexer_q_rope_quant", "index_rope"),
                               (layer, "_run_parallel_input_projections", "input_parallel"),
                               (layer, "_prepare_and_attn_fn", "prepare_parallel")))
                for name, compressor in (("main_gate", layer.compressor), ("index_gate", idx.compressor)):
                    leaves[name] = partial(torch.mm, hidden, compressor.fused_wkv_wgate.weight.T,
                                           out_dtype=torch.float32)
            for obj, attr, name in fields:
                stack.enter_context(patch.object(obj, attr, capture(name, getattr(obj, attr))))
            yield


def profile_graph(graph):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from harness.collect.worker_attention import launch_geometry

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "trace.json"
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    gpu = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda x: x["ts"])
    if not gpu:
        raise ValueError("native graph profiler returned no kernel events")
    origin = gpu[0]["ts"]
    return [dict(kernel=e["name"].split("<", 1)[0], launch=launch_geometry(e), stream=e["args"]["stream"],
                 start_us=e["ts"] - origin, us=e["dur"]) for e in gpu]


def stage_spans(variant, events):
    def generic(regs, shared):
        node, = (e for e in events if e["kernel"] == "Kernel" and e["launch"]["shared memory"] == shared
                 and e["launch"]["registers per thread"] == regs)
        return node

    rms, inverse = generic(26, 16), generic(62, 0)
    core, = (e for e in events if "head64::flash_fwd_splitkv" in e["kernel"])
    if variant == "csa":
        mapping = generic(31, 16)
        clear, = (e for e in events if "vectorized_elementwise_kernel" in e["kernel"])
        scan_begin, core_begin = clear["start_us"], mapping["start_us"]
    else:
        scan_begin = core_begin = core["start_us"]
    first, last = events[0], events[-1]
    start_prepare = rms["start_us"] + rms["us"]
    start_output = inverse["start_us"]
    return dict(input=rms["start_us"] - first["start_us"], normal=rms["us"],
                prepare=scan_begin - start_prepare, scan=core_begin - scan_begin,
                core=start_output - core_begin, output=last["start_us"] + last["us"] - start_output)
