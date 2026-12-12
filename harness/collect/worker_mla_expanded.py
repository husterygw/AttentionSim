"""Observe the scheduler and GPU activity of native BF16 MLA prefill."""

import json
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.mla_worker_module import GEMM
from harness.collect.worker_attention import AttentionTraceWorkerExtension, activity, batch, engine, gpu_events
from harness.native import persist
from harness.validation.mla_eval import verified


def stage_kind(kernel):
    name = kernel.lower()
    if "flashattentionforwardsm100" in name:
        return "attention"
    if "flashpreparescheduler" in name:
        return "prepare"
    if "flashattentionforwardcombine" in name:
        return "combine"
    if "gather_and_maybe_dequant_cache" in name or "gather_mla_context_cache" in name:
        return "gather"
    if "concatmlak" in name or "concat_mla_k" in name:
        return "concat"
    if "merge_attn_states" in name or "accumulate_mla_context" in name:
        return "merge"
    if GEMM.search(kernel) or "splitkreduce" in name:
        return "projection"
    if "copy" in name or "memcpy" in name or "index_put" in name:
        return "copy"
    if "fillfunctor" in name or "memset" in name:
        return "fill"
    return None


def label(stages, chunks):
    """Turn ordered stages into current and history work without reordering GPU events."""
    seen_attention = 0
    history = -1
    merged = 0
    output = []
    for raw in stages:
        kind = stage_kind(raw["kernel"])
        if kind is None:
            raise ValueError(f"unexpected kernel in MLA forward: {raw['kernel']}")
        if kind == "gather":
            history += 1
        segment = "current" if history < 0 else "history"
        if kind == "attention":
            seen_attention += 1
        if kind == "merge":
            merged += 1
        output.append(dict(raw, kind=kind, segment=segment, index=history))
    if seen_attention != chunks + 1 or history != chunks - 1 or bool(merged) != bool(chunks):
        raise ValueError(f"MLA history and merge boundaries disagree: {chunks=}, {seen_attention=}, {history=}, {merged=}")
    return output


def grouped(stages):
    rows = []
    for stage in stages:
        key = tuple(stage[k] for k in ("kind", "segment", "index"))
        if rows and rows[-1]["key"] == key and stage["kind"] in ("projection", "copy"):
            rows[-1]["members"].append(stage)
        else:
            rows.append(dict(key=key, members=[stage]))
    return rows


class ExpandedWorkerExtension(AttentionTraceWorkerExtension):
    def attention_sim_enable_expanded(self):
        if not self.use_v2_model_runner:
            raise ValueError("the expanded MLA observer requires the native V2 model runner")
        runner = self.model_runner
        tables = runner.block_tables
        if tables.num_kv_cache_groups != 1:
            raise ValueError("expected one BF16 MLA page table")
        physical = {}
        self._attention_sim_expanded = None
        self._attention_sim_chunks = None
        append = tables.append_block_ids
        prepare = runner.model_state.prepare_attn

        def append_with_pages(req_index, new_block_ids, overwrite):
            append(req_index, new_block_ids, overwrite)
            if overwrite:
                physical[req_index] = []
            physical.setdefault(req_index, []).extend(new_block_ids[0])

        def prepare_with_geometry(input_batch, *args, **kwargs):
            metadata = prepare(input_batch, *args, **kwargs)
            count = input_batch.num_reqs
            actual = input_batch.num_scheduled_tokens[:count]
            if count and input_batch.has_prefill and (actual > 1).all():
                past = input_batch.num_computed_tokens_np[:count]
                page = tables.block_sizes[0]
                rows = [physical[int(i)][: (p + q + page - 1) // page] for i, p, q in zip(
                    input_batch.idx_mapping_np[:count], past, actual, strict=True)]
                first = next(iter(metadata.values()))
                prefill = first.prefill
                context = prefill.chunked_context
                self._attention_sim_chunks = context.chunks if context else ()
                self._attention_sim_expanded = dict(past=past.tolist(), query=actual.tolist(), rows=rows, page_size=page,
                                                   backend=prefill.prefill_backend.get_name())
            return metadata

        tables.append_block_ids = append_with_pages
        runner.model_state.prepare_attn = prepare_with_geometry

    def attention_sim_last_expanded(self):
        if self._attention_sim_expanded is None:
            return None
        return dict(self._attention_sim_expanded, chunks=[dict(first=c.request_slice.start, starts=c.starts.tolist(),
                          lengths=c.seq_lens.tolist()) for c in self._attention_sim_chunks])


def inspect(path, observed):
    _, steps, partitions = gpu_events(path)
    events, graph_launches = partitions[-1]
    if len(steps) != 1 or steps[0][0] != (len(observed["query"]), sum(observed["query"]), 0, 0):
        raise ValueError(f"the trace has unexpected scheduler steps: {steps}")
    writer, = [i for i, e in enumerate(events) if "concat_and_cache_mla_kernel" in e["name"]]
    indices = [i for i, e in enumerate(events) if stage_kind(e["name"]) in ("attention", "merge", "combine")]
    end = next(i for i in range(indices[-1] + 1, len(events)) if stage_kind(events[i]["name"]) == "projection")
    forward = events[writer + 1:end]
    active = activity(forward)
    stages = label(active["timeline"], len(observed["chunks"]))
    core_events = [e for e, s in zip(forward, stages, strict=True)
                   if s["kind"] in ("prepare", "attention", "combine", "merge")
                   or (s["kind"] in ("copy", "fill") and s["segment"] == "history")]
    return dict(geometry=observed, stages=stages, graph_launches=graph_launches,
                times_us=dict(forward_mha=active["busy_us"], core=activity(core_events)["busy_us"],
                              kv_update=events[writer]["dur"]))


def collect(rows, work, out, *, repeats=3, forecast_id=None):
    work.mkdir(parents=True, exist_ok=True)
    trace_dir = work / "traces"
    with engine(rows[0], rows, trace_dir, worker_extension_cls=__name__ + ".ExpandedWorkerExtension") as llm:
        llm.collective_rpc("attention_sim_enable_expanded")
        specs = llm.collective_rpc("attention_sim_cache_specs")
        for r in rows:
            output = work / f"{r['id']}.json"
            if output.is_file():
                continue
            b, p, q = r["b"], r["p"], r["q"]
            request = [dict(prompt_token_ids=[2 + (j + 37 * i) % 1000 for j in range(p + q)]) for i in range(b)]
            samples = []
            for i in range(-1, repeats):
                if llm.llm_engine.vllm_config.cache_config.enable_prefix_caching:
                    llm.reset_prefix_cache()
                if p:
                    batch(llm, [dict(prompt_token_ids=r["prompt_token_ids"][:p + 1]) for r in request], 1)
                if i >= 0:
                    existing = set(trace_dir.rglob("*.pt.trace.json.gz"))
                    llm.start_profile(profile_prefix=f"{r['id']}-{i}")
                try:
                    batch(llm, request, 1)
                finally:
                    if i >= 0:
                        llm.stop_profile()
                if i >= 0:
                    observed, = llm.collective_rpc("attention_sim_last_expanded")
                    if observed is None or (observed["past"], observed["query"]) != ([p] * b, [q] * b):
                        raise ValueError(f"scheduled MLA Q/P differs from {r['id']}: {observed}")
                    trace, = set(trace_dir.rglob("*.pt.trace.json.gz")) - existing
                    samples.append(inspect(trace, observed))
                    trace.unlink()
            persist(output, dict(case=r, samples=samples, layer_cache_specs=specs))
            print(r["id"], [round(s["times_us"]["forward_mha"], 3) for s in samples], flush=True)
    doc = dict(forecast_id=forecast_id, rows=[json.loads((work / f"{r['id']}.json").read_text()) for r in rows])
    persist(out, dict(doc, id=digest(doc)))


def collect_frozen(lock, work, out, phase):
    f = verified(lock)
    collect([r for r in f["rows"] if r["phase"] == phase], work, out, forecast_id=f["id"])
