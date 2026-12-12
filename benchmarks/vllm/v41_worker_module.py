"""V4.1 single-layer CUDA Graph probes bound to native worker allocations."""

from contextlib import ExitStack, contextmanager
from functools import partial
from math import ceil
from unittest.mock import patch

import torch

from benchmarks.vllm.v4_worker_module import profile_graph
from harness.collect.graph_time import sample
from microbench.v41_compressor_worker import record_bytes
from microbench.v41_decode_worker import DecodeAudit

ROLE_NAMES = ("swa", "c2_full", "c2_reuse", "c1_full", "c1_reindex", "c1_reuse")


class ModuleAudit(DecodeAudit):
    def _layers(self):
        ctx = self.model_runner.compilation_config.static_forward_context
        layers = [layer for layer in ctx.values() if hasattr(layer, "_forward_decode_mega")]
        if [x.compress_ratio for x in layers] != [0, 2, 2, 1, 1, 1]:
            raise ValueError("unexpected V4.1 layer sharing topology")
        return dict(zip(ROLE_NAMES, layers, strict=True))

    def attention_sim_v41_module_config(self):
        layer = self._layers()["c1_full"]
        cfg = self.model_runner.vllm_config.model_config.hf_config
        return dict(hidden=layer.hidden_size, q_rank=layer.q_lora_rank, o_rank=layer.o_lora_rank,
                    heads=layer.n_local_heads, o_groups=layer.n_local_groups, index_heads=layer.indexer.n_head,
                    candidate_blocks=layer.candidate_topk_blocks, candidate_block_size=layer.candidate_block_size,
                    quant_block=list(layer.fused_wqa_wkv.weight_block_size),
                    capture_max_length=self.model_runner.vllm_config.model_config.max_model_len,
                    rms_epsilon=cfg.rms_norm_eps, backend=layer.backend_cls.get_name())

    def attention_sim_v41_test_weights(self):
        # The dummy loader can generate NaN FP8 byte codes. Keep the prepared
        # layouts and pointers, and set finite data before any timing.
        torch.manual_seed(83217)
        with torch.inference_mode():
            for layer in self._layers().values():
                linears = [layer.fused_wqa_wkv, layer.wq_b, layer.wo_a, layer.wo_b]
                if layer.indexer is not None:
                    linears.append(layer.indexer.wq_b)
                for linear in linears:
                    w, scale = linear.weight, linear.weight_scale
                    x = torch.randn_like(w, dtype=torch.float32)*.63
                    w.copy_(x.to(torch.float8_e4m3fn).view(w.dtype))
                    if scale.dtype in (torch.int32, torch.int64):
                        scale.fill_(int.from_bytes(bytes([123]) * scale.element_size(), "little"))
                    elif scale.dtype in (torch.float16, torch.bfloat16, torch.float32):
                        scale.fill_(.0625)
                    else:
                        scale.view(torch.uint8).fill_(123)

    @contextmanager
    def _native_v41(self):
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context

        batch, attn, mode = self._v41_decode
        cfg = self.model_runner.vllm_config
        m = batch.num_tokens_after_padding
        if mode.name != "FULL" or not m:
            raise ValueError("expected the V2 FULL decode metadata")
        with torch.inference_mode(), set_current_vllm_config(cfg), set_forward_context(
                attn, cfg, num_tokens=m, is_padding=batch.is_padding):
            yield batch, attn, m

    def attention_sim_v41_module(self, roles, *, probe=False, trace=False):
        from harness.collect.mla_worker_decode import kernel_timings

        results = {}
        with self._native_v41() as (batch, attn, m):
            layers = self._layers()
            b = batch.num_reqs
            past = batch.num_computed_tokens_np[:b].tolist()
            pos = batch.positions
            torch.manual_seed(771 + b)
            hidden = torch.randn((m, 5120), dtype=torch.bfloat16, device="cuda") * .075
            initialize_history(layers, attn, past)
            for role in roles:
                layer = layers[role]

                def run():
                    return layer(pos, hidden)

                if role in ("c2_reuse", "c1_reindex", "c1_reuse"):
                    producer = layers["c2_full" if role == "c2_reuse" else "c1_full"]
                    # A FULL capture writes the same index buffer and candidate
                    # fields as the original graph, even below Top-K capacity.
                    prime = torch.cuda.CUDAGraph()
                    producer(pos, hidden)
                    with torch.cuda.graph(prime):
                        producer(pos, hidden)
                        if role == "c1_reuse":
                            layers["c1_reindex"](pos, hidden)
                    prime.replay()
                leaves, pairs = {}, []
                run()
                graph = torch.cuda.CUDAGraph()
                with tape(layer, leaves, pairs) if probe else ExitStack():
                    with torch.cuda.graph(graph):
                        output = run()
                graph.replay()
                if not bool(output[:b].isfinite().all()):
                    raise ValueError(f"nonfinite layer output on {role}")
                first = output[:b].clone()
                indices = selected_rows(layer, past)
                graph.replay()
                follow = selected_rows(layer, past)
                stable = [i for i, (a, z) in enumerate(zip(indices, follow, strict=True)) if a == z]
                if not bool(output[:b].isfinite().all()) or (role.endswith("reuse") and len(stable) != b):
                    raise ValueError("replay changed published indices or produced nonfinite output")
                if stable:
                    torch.testing.assert_close(output[stable], first[stable], rtol=.08, atol=.04)
                written = check_writes(layer, attn, past, graph)
                observed = dict(past=past, graph_batch=m, written=written, repeatable_rows=len(stable))
                if probe:
                    leaves["compressor_projection"] = partial(torch.mm, hidden, layer.compressor.fused_wkv_wgate.weight.T,
                                                               out_dtype=torch.float32) if layer.compressor is not None else None
                    observed["leaves"] = {name: dict(events=primitives(kernel_timings(op, launch_details=True))
                                                       if name not in ("input", "output") else [], graph_us=sample(op))
                                           for name, op in leaves.items() if op is not None}
                    observed["pairs"] = [dict(parallel=sample(parallel), serial=sample(serial))
                                         for parallel, serial in pairs]
                    # Detach the consumer and its real prefix from output
                    # projection. Replay the previous output separately before
                    # the prefix to reproduce the preceding weight accesses.
                    consumer_graph = torch.cuda.CUDAGraph()
                    with patch.object(layer, "_o_proj", lambda out, _: out.data):
                        with torch.cuda.graph(consumer_graph):
                            leaves["output"]()
                            run()
                    consumer_graph.replay()
                    observed["consumer"] = consumer_spans(last_replay(consumer_graph), role)
                else:
                    observed["samples_us"] = sample(run)
                if trace:
                    observed["launches"] = last_replay(graph)
                results[role] = observed
        return results


def check_writes(layer, attn, past, graph):
    b = len(past)
    swa = layer.swa_cache_layer
    active = [(swa.kv_cache, attn[swa.prefix].slot_mapping[:b].tolist(), 512)]
    if layer.compressor is not None:
        idx = layer.indexer.k_cache
        for cache, prefix, width in ((layer.kv_cache, layer.compressed_cache_prefix, 256),
                                     (idx.kv_cache, idx.prefix, 128)):
            slots = attn[prefix].slot_mapping[:b].tolist()
            expected = [(p+1) % layer.compress_ratio == 0 for p in past]
            if [i >= 0 for i in slots] != expected:
                raise ValueError("compressed writes disagree with native publication rules")
            active.append((cache, slots, width))
    snapshots, counts = [], []
    for cache, slots, width in active:
        counts.append(sum(i >= 0 for i in slots))
        for slot in slots:
            if slot >= 0:
                for part in record_bytes(cache, slot, width):
                    snapshots.append((part, part.clone()))
                    part.fill_(0x33)
    graph.replay()
    for written, expected in snapshots:
        torch.testing.assert_close(written, expected, rtol=0, atol=0)
    if counts[0] != b:
        raise ValueError("missing an active SWA write")
    return counts


def selected_rows(layer, past):
    if not layer.compress_ratio:
        return [()] * len(past)
    result = []
    for p, row in zip(past, layer.topk_indices_buffer[:len(past)].tolist(), strict=True):
        visible = (p+1)//layer.compress_ratio
        ids = tuple(sorted(i for i in row if i >= 0))
        if len(ids) != min(512, visible) or len(set(ids)) != len(ids) or (ids and ids[-1] >= visible):
            raise ValueError(f"invalid native selected IDs for {p}")
        result.append(ids)
    return result


def initialize_history(layers, attn, past):
    """Set finite test records in the real pages used by the detached layer."""
    for layer in layers.values():
        swa = layer.swa_cache_layer
        slots = attn[swa.prefix].decode_swa_indices[:len(past)].flatten().tolist()
        ids = {slot//32 for slot in slots if slot >= 0}
        fill_pages(swa.kv_cache, ids, 512)
        if layer.compressor is None:
            continue
        r, page = layer.compress_ratio, 128//layer.compress_ratio
        index = layer.indexer.k_cache
        for cache, table, width in (
            (layer.kv_cache, attn[layer.compressed_cache_prefix].block_table, 256),
            (index.kv_cache, attn[index.prefix].decode.block_table, 128),
        ):
            table = table[:len(past)].tolist()
            ids = {p for row, n in zip(table, past, strict=True) for p in row[:ceil(((n+1)//r)/page)]}
            fill_pages(cache, ids, width)
        if layer.compressor.state_cache is not None:
            state = layer.compressor.state_cache
            ids = {s//8 for s in attn[state.prefix].slot_mapping[:len(past)].tolist()}
            for i in ids:
                state.kv_cache[i].normal_(0., .13)


def fill_pages(cache, ids, payload):
    if not ids:
        return
    block, width = cache.shape[1:]
    pages = torch.tensor(sorted(ids), device="cuda", dtype=torch.long)
    flat = torch.empty((len(ids), block*width), device="cuda", dtype=torch.uint8)
    raw = flat[:, :block*payload]
    if payload == 256:
        raw.random_(0, 256)
    else:
        x = torch.randn(raw.shape, device="cuda")*.17
        raw.copy_(x.to(torch.float8_e4m3fn).view(torch.uint8))
    scales = flat[:, block*payload:]
    if payload == 128:
        scales.view(torch.float32).fill_(.5)
    else:
        scales.fill_(127 if payload == 512 else 0x28)
    cache.index_copy_(0, pages, flat.view(-1, block, width))


def primitives(events):
    return [dict(kernel=e["kernel"].split("<", 1)[0], launch=e["launch"], us=e["us"]) for e in events]


def last_replay(graph):
    events = profile_graph(graph)
    if len(events) % 3:
        raise ValueError("incomplete native module replay")
    return events[len(events)*2//3:]


def consumer_spans(events, role):
    from microbench.v41_decode_resource import CORE, MAP

    fused, = [e for e in events if CORE in e["kernel"]]
    mapping = [e for e in events if MAP in e["kernel"]]
    start = (mapping or [fused])[0]["start_us"]
    end = fused["start_us"]+fused["us"]
    index = [e for e in events if "::sm100_paged_mqa_logits" in e["kernel"] and not e["kernel"].endswith("metadata")]
    if bool(index) != (role.endswith("full") or role == "c1_reindex"):
        raise ValueError(f"native layer ran unexpected indexer for {role}")
    norm, = [e for e in events if e["kernel"] == "_q_kv_norm_quant_kernel"]
    first_input = events[3]  # previous wo_a, activation quantization, wo_b
    if ("fp8_fp4_gemm" not in events[0]["kernel"] or "mxfp8_quantize" not in events[1]["kernel"]
            or "blockscaled_gemm" not in events[2]["kernel"]):
        raise ValueError("previous output does not match the observed three-kernel projection")
    prepare_end = start
    answer = dict(core=end-start, fused=fused["us"], map=(fused["start_us"]-start),
                  input=norm["start_us"]-first_input["start_us"], norm=norm["us"],
                  output=events[2]["start_us"]+events[2]["us"]-events[0]["start_us"])
    if index:
        scan, = index
        topk, = [e for e in events if "cooperative_topk" in e["kernel"]]
        prefix = [e for e in events if e["start_us"] < scan["start_us"] and e["stream"] == scan["stream"]]
        clear = prefix[-1]
        if "elementwise_kernel" not in clear["kernel"]:
            raise ValueError(f"missing prepared index clear {clear}")
        prepare_end = clear["start_us"]
        answer.update(indexer=topk["start_us"]+topk["us"]-clear["start_us"], scan=scan["us"],
                      topk=topk["us"], index_to_core=start-topk["start_us"]-topk["us"])
    answer["prepare"] = prepare_end-norm["start_us"]-norm["us"]
    return answer


@contextmanager
def tape(layer, leaves, pairs):
    from vllm.models.deepseek_v41 import attention
    from vllm.models.deepseek_v41.nvidia import flash_mla_mega_attn as mega

    def record(name, fn):
        def captured(*args, **kwargs):
            leaves[name] = partial(fn, *args, **kwargs)
            return fn(*args, **kwargs)
        return captured

    native_pair = attention.maybe_execute_in_parallel

    def pair(main, aux, *args, **kwargs):
        def serial():
            return main(), aux()
        pairs.append((partial(native_pair, main, aux, *args, **kwargs), serial))
        return native_pair(main, aux, *args, **kwargs)

    with ExitStack() as stack:
        fields = [(layer, "_run_parallel_input_projections", "input"),
                  (layer, "_fused_wqa_wkv_gemm", "input_qkv"),
                  (layer, "_split_qkv_and_norm", "norm"),
                  (layer, "_wq_b_proj", "query"), (layer, "_fused_qnorm_rope_kv_insert", "swa"),
                  (layer, "_o_proj", "output"), (mega, "fp8_einsum", "output_grouped"),
                  (layer, "_wo_b_proj", "output_b")]
        if layer.indexer is not None:
            fields += [(layer.indexer.weights_proj, "forward", "index_weight"),
                       (layer.indexer, "forward_q", "index_q")]
        for obj, attr, tag in fields:
            stack.enter_context(patch.object(obj, attr, record(tag, getattr(obj, attr))))
        stack.enter_context(patch.object(attention, "maybe_execute_in_parallel", pair))
        yield
