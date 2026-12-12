"""Trace real vLLM requests for attention dispatch and GPU boundary validation."""

import argparse
import gzip
import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from harness.collect.mla_worker_module import DIMS, EXECUTE, QUANT
from harness.native import persist

DENSE_CORE = re.compile(
    r"fmhaSm|fmha.*reduction|xqa_.*kernel|Batch(?:Prefill|Decode)WithPagedKVCache", re.I
)
GDN_CORE = re.compile(
    r"flashinfergdn_kernelsblackwell|fused_recurrent_gated_delta_rule_packed_decode_kernel"
)
KDA_DECODE = re.compile(r"kda_decode_fusion(?:_many_heads)?_kernel")
MLA_PAGED_CORE = re.compile(r"fmhaSm.*PagedKvDenseP32.*ForGen|fmhaReduction", re.I)
TIMED_CORES = {"dense": DENSE_CORE, "gdn": GDN_CORE, "kda": KDA_DECODE, "mla_paged": MLA_PAGED_CORE}


def model_config(case):
    kind = case["kind"]
    base = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "head_dim": 128,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": case.get("kv_heads", 1 if kind == "dcp" else 8),
        "num_hidden_layers": 1,
        "max_position_embeddings": 32768,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "vocab_size": 1024,
        "bos_token_id": 0,
        "eos_token_id": 1,
    }
    if kind == "gdn":
        base.update(
            model_type="qwen3_5_text",
            architectures=["Qwen3_5ForCausalLM"],
            hidden_size=4096,
            intermediate_size=12288,
            layer_types=["linear_attention"],
            full_attention_interval=2,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=16,
            linear_num_value_heads=32,
        )
    elif kind in ("mla", "mla_paged", "dsa", "pcp"):
        base = dict(DIMS)
        if kind == "dsa":
            base.update(
                architectures=["DeepseekV32ForCausalLM"],
                model_type="deepseek_v32",
                index_topk=2048,
                index_n_heads=64,
                index_head_dim=128,
                first_k_dense_replace=3,
                quantization_config=dict(QUANT["fp8_block"], scale_fmt="ue8m0"),
            )
            if "heads" in case:
                base["num_attention_heads"] = case["heads"]
    elif kind in ("kda", "gated"):
        base.update(
            model_type="kimi_linear",
            architectures=["KimiLinearForCausalLM"],
            hidden_size=7168,
            intermediate_size=18432,
            num_attention_heads=case.get("heads", 96),
            num_key_value_heads=case.get("heads", 96),
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            mla_use_nope=True,
            mla_use_output_gate=True,
            first_k_dense_replace=2,
            hidden_act="silu",
            linear_attn_config={
                "full_attn_layers": [1] if kind == "gated" else [],
                "kda_layers": [1] if kind == "kda" else [],
                "num_heads": case.get("heads", 96),
                "head_dim": 128,
                "short_conv_kernel_size": 4,
                "use_full_rank_gate": True,
                "gate_lower_bound": -5.0,
            },
        )
        if kind == "gated":
            base["num_hidden_layers"] = 2
            base["linear_attn_config"]["kda_layers"] = [2]
    elif kind in ("v4", "v41"):
        ratio = case.get("ratio", 0)
        base.update(
            model_type="deepseek_v4" if kind == "v4" else "deepseek_v41",
            architectures=[
                "DeepseekV4ForCausalLM" if kind == "v4" else "DeepseekV41ForCausalLM"
            ],
            hidden_size=4096,
            head_dim=512,
            num_attention_heads=64,
            num_key_value_heads=1,
            o_groups=8,
            q_lora_rank=1024,
            o_lora_rank=1024,
            qk_rope_head_dim=64,
            index_n_heads=64,
            index_head_dim=128,
            index_topk=512,
            compress_ratios=[ratio],
            sliding_window=128,
            rope_theta=10000,
            compress_rope_theta=160000,
            rope_scaling={
                "rope_type": "yarn",
                "factor": 1,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 4096,
            },
            hc_mult=4,
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
            num_hash_layers=0,
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=2,
            moe_intermediate_size=1024,
            scoring_func="sqrtsoftplus",
            swiglu_limit=10.0,
            routed_scaling_factor=1.5,
            topk_method="noaux_tc",
            norm_topk_prob=True,
            num_nextn_predict_layers=0,
            quantization_config=dict(QUANT["fp8_block"], scale_fmt="ue8m0"),
        )
        if kind == "v41":
            # Compressed YaRN tables use original_length * factor, even
            # when max_position_embeddings is larger. Cover every test row.
            base["rope_scaling"]["original_max_position_embeddings"] = base["max_position_embeddings"]
            # An SWA layer still lives in a model with compressed KV sources.
            # The split-projection model uses the last source as its cut point.
            sources = [0] if ratio else [1, 2]
            if not ratio:
                base.update(num_hidden_layers=3, compress_ratios=[0, 2, 1])
            base.update(
                kv_source_layer_ids=sources,
                index_source_layer_ids=sources,
                candidate_source_layer_id=sources[-1],
                candidate_topk_blocks=8,
                candidate_block_size=128,
                engram_layer_ids=[],
            )
            if case.get("v41_index_sharing"):
                base.update(
                    num_hidden_layers=6,
                    compress_ratios=[0, 2, 2, 1, 1, 1],
                    kv_source_layer_ids=[1, 3],
                    index_source_layer_ids=[1, 3, 4],
                    candidate_source_layer_id=3,
                    candidate_topk_blocks=2048,
                    candidate_block_size=8,
                    index_n_heads=32,
                )
            if case.get("v41_flash_dimensions"):
                base.update(hidden_size=5120, q_lora_rank=1280, rms_norm_eps=1e-20)
            base["quantization_config"]["weight_block_size"] = [32, 32]
            base["quantization_config"]["expert_dtype"] = "fp4"
            top = {
                k: base.pop(k)
                for k in ("model_type", "architectures", "quantization_config")
            }
            base = {**top, "text_config": {**base, "model_type": "deepseek_v41_text"}}
        elif case.get("mixed"):
            base.update(num_hidden_layers=3, compress_ratios=[128, 4, 0])
    return base


def gpu_events(path):
    with gzip.open(path, "rt") as f:
        doc = json.load(f)
    events = doc["traceEvents"]
    kernels = sorted(
        (e for e in events if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}),
        key=lambda e: e["ts"],
    )
    steps = [
        (tuple(map(int, m.groups())), e["ts"], e["ts"] + e["dur"])
        for e in events
        if e.get("cat") == "user_annotation"
        and (m := EXECUTE.fullmatch(e["name"]))
        and any(map(int, m.groups()))
    ]
    steps.sort(key=lambda step: step[1])
    partitions = []
    for _, start, end in steps:
        launches = [
            e
            for e in events
            if e.get("cat") in {"cuda_runtime", "cuda_driver"}
            and start <= e["ts"] < end
            and e.get("args", {}).get("correlation") is not None
        ]
        correlations = {e["args"]["correlation"] for e in launches}
        selected = [
            e for e in kernels if e.get("args", {}).get("correlation") in correlations
        ]
        graphs = sum(e["name"] == "cudaGraphLaunch" for e in launches)
        partitions.append((selected, graphs))
    return kernels, steps, partitions


def launch_geometry(event):
    args = event.get("args", {})
    return {key: args[key] for key in ("grid", "block", "shared memory", "registers per thread")
            if key in args}


def activity(events):
    if not events:
        raise ValueError("empty GPU boundary")
    begin = events[0]["ts"]
    end = begin
    busy = 0.0
    trace = []
    for e in events:
        start, duration = e["ts"], e["dur"]
        busy += max(0.0, start + duration - max(start, end))
        end = max(end, start + duration)
        trace.append(
            {
                "kernel": e["name"],
                "start_us": start - begin,
                "duration_us": duration,
                "stream": e.get("args", {}).get("stream"),
                "launch": launch_geometry(e),
            }
        )
    return {"busy_us": busy, "span_us": end - begin, "timeline": trace}


def inspect_trace(path, case, *, diagnostic=False, capture_pages=False):
    kernels, steps, partitions = gpu_events(path)
    last, graphs = partitions[-1] if partitions else ([], 0)
    if diagnostic:
        return {
            "schedule": [s[0] for s in steps],
            "graph_launches": graphs,
            "kernels": [e["name"] for e in kernels],
            "final_kernels": [e["name"] for e in last],
            "step_kernels": [
                {
                    "schedule": step[0],
                    "graphs": graph_count,
                    "kernels": [e["name"] for e in events],
                }
                for step, (events, graph_count) in zip(steps, partitions, strict=True)
            ],
        }
    b, q, p = (case[a] for a in ("b", "q", "p"))
    phase = case["phase"]
    if case["kind"] == "gdn" and phase == "chunk":
        from attention_sim.paths.sm100.worker_attention import gdn_chunk_parts

        expected = [(b, b * tokens, 0, 0) for tokens in gdn_chunk_parts(q)]
        schedule = [s[0] for s in steps]
        if schedule != expected:
            raise ValueError(f"worker scheduled {schedule}, expected {expected}")
        cores = [
            activity([e for e in part if GDN_CORE.search(e["name"])])
            for part, _ in partitions
        ]
        return {
            "core": {
                "busy_us": sum(c["busy_us"] for c in cores),
                "timeline": [e for c in cores for e in c["timeline"]],
            },
            "steps": cores,
            "schedule": schedule,
            "graph_launches": graphs,
        }
    if phase == "decode":
        expect = (0, 0, b, b)
    else:
        expect = (b, b * q, 0, 0)
    if not steps or steps[-1][0] != expect:
        raise ValueError(
            f"worker scheduled {[s[0] for s in steps]}, expected final step {expect}"
        )
    pattern = TIMED_CORES[case["kind"]]
    selected = [e for e in last if pattern.search(e["name"])]
    if case["kind"] == "dense":
        phase_token = "ForGen" if phase == "decode" else "Context"
        selected = [
            e
            for e in selected
            if phase_token in e["name"] or "fmhaReduction" in e["name"]
        ]
    if phase == "decode" and graphs != 1:
        raise ValueError("expected one CUDA graph in the final decode step")
    result = {
        "core": activity(selected),
        "schedule": [s[0] for s in steps],
        "graph_launches": graphs,
    }
    if capture_pages:
        writer = r"concat_and_cache_mla" if case["kind"] == "mla_paged" else r"reshape_and_cache|reshape.*kv_cache"
        updates = [e for e in last if re.search(writer, e["name"], re.I)]
        result["kv_update"] = activity(updates) if updates else None
        if case.get("capture_decode_stages"):
            core_index = last.index(selected[0])
            stream = selected[0].get("args", {}).get("stream")
            prior = [e for e in last[:core_index] if e.get("args", {}).get("stream") == stream]
            if case["kind"] == "mla_paged":
                q_pattern = (r"cat.*clamp.*(?:reciprocal|view)|mla_decode_concat_quant_fp8" if case["cache"] == "fp8"
                             else r"CatArrayBatchedCopy|catArrayBatchedCopy|cat_cuda|CatArray")
            else:
                q_pattern = r"(?:static_)?scaled_fp8_quant|fused.*(?:qk|rope).*quant"
            quant = [e for e in prior if re.search(q_pattern, e["name"], re.I)]
            result["query_prepare"] = activity(quant) if quant else None
            if case["kind"] == "mla_paged" and quant:
                result["q_core"] = activity(sorted(quant + selected, key=lambda e: e["ts"]))
            if updates:
                result["writer_context"] = activity(
                    last[max(0, last.index(updates[0])-3):core_index+1]
                )
    return result


@contextmanager
def engine(case, rows, trace_dir, audit_fast_start=False, *,
           worker_extension_cls="harness.collect.worker_attention.AttentionTraceWorkerExtension",
           kv_cache_bytes=None, graph_sizes=None, max_batch_tokens=None):
    import torch
    import vllm
    from vllm import LLM

    if vllm.__version__ != "0.32.0" or torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("requires installed vLLM 0.32.0 on B200")
    budget = max(c["b"] * (c["q"] + c["p"]) for c in rows)
    max_len = case.get("capture_max_length", 8192)
    kind = case["kind"]
    max_seqs = max(c["b"] for c in rows)
    kv_bytes = (
        2 * 128 * case.get("kv_heads", 32) * (1 if case.get("cache") == "fp8" else 2)
    )
    cache_bytes = max(512 << 20, (budget + 32 * max_seqs) * kv_bytes + (64 << 20))
    with TemporaryDirectory(prefix="worker-attention-model-") as folder:
        (Path(folder) / "config.json").write_text(json.dumps(model_config(case)))
        args = dict(
            model=folder,
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=max_len,
            max_num_batched_tokens=max(max_len, budget + max_seqs),
            max_num_seqs=max_seqs,
            kv_cache_memory_bytes=cache_bytes if kv_cache_bytes is None else kv_cache_bytes,
            enable_prefix_caching=any(c["phase"] == "chunk" for c in rows),
            kv_cache_dtype="fp8" if case.get("cache") == "fp8" else "auto",
            worker_extension_cls=worker_extension_cls,
            profiler_config={
                "profiler": "torch",
                "torch_profiler_dir": str(trace_dir),
                "ignore_frontend": True,
                "torch_profiler_with_stack": False,
                "torch_profiler_dump_cuda_time_total": False,
            },
        )
        if kind == "dcp":
            args.update(tensor_parallel_size=2, decode_context_parallel_size=2)
        if kind == "pcp":
            args.update(prefill_context_parallel_size=2)
        if kind == "gdn":
            args.update(mamba_ssm_cache_dtype="float32")
        if case.get("draft_tokens"):
            args["speculative_config"] = {
                "method": "ngram",
                "num_speculative_tokens": case["draft_tokens"],
                "prompt_lookup_min": 1,
                "prompt_lookup_max": 1,
            }
        if case.get("cache_block_size"):
            args["block_size"] = case["cache_block_size"]
        if kind == "v41":
            args.update(language_model_only=True)
        if graph_sizes:
            args["compilation_config"] = dict(cudagraph_capture_sizes=list(graph_sizes))
        if max_batch_tokens:
            args["max_num_batched_tokens"] = max_batch_tokens
        if audit_fast_start:
            args["kernel_config"] = {
                "enable_jit_warmup": False,
                "enable_flashinfer_autotune": False,
            }
        llm = LLM(**args)
        try:
            yield llm
        finally:
            llm.llm_engine.engine_core.shutdown()


def batch(llm, prompts, count):
    from vllm import SamplingParams

    params = SamplingParams(
        temperature=0, max_tokens=count, ignore_eos=True, detokenize=False
    )
    core = llm.llm_engine.engine_core
    core.call_utility("pause_scheduler", "keep", False)
    try:
        llm.enqueue(prompts, params, use_tqdm=False)
    finally:
        core.call_utility("resume_scheduler")
    outputs = llm.wait_for_completion(use_tqdm=False)
    if len(outputs) != len(prompts) or any(
        len(r.outputs[0].token_ids) != count for r in outputs
    ):
        raise ValueError("unexpected worker completion count")


class AttentionTraceWorkerExtension:
    def attention_sim_cache_specs(self):
        return {
            name: {
                "type": type(spec).__name__,
                "block_size": spec.block_size,
                "dtype": str(getattr(spec, "dtype", getattr(spec, "dtypes", ()))),
                "bytes_per_page": spec.page_size_bytes,
            }
            for name, spec in self.get_kv_cache_spec().items()
        }

    def attention_sim_enable_decode_pages(self, capture_bucket=False):
        """Observe host-side paging state outside CUDA Graph capture."""
        runner = self.model_runner
        self._attention_sim_decode_pages = None
        if self.use_v2_model_runner:
            tables = runner.block_tables
            if tables.num_kv_cache_groups != 1:
                raise ValueError("the paging observer expects one full attention cache group")
            physical = {}
            append = tables.append_block_ids
            prepare_attn = runner.prepare_attn

            def append_with_pages(req_index, new_block_ids, overwrite):
                append(req_index, new_block_ids, overwrite)
                if overwrite:
                    physical[req_index] = []
                physical.setdefault(req_index, []).extend(new_block_ids[0])

            def prepare_v2(batch):
                result = prepare_attn(batch)
                past = batch.num_computed_tokens_np[:batch.num_reqs]
                scheduled = batch.num_scheduled_tokens[:batch.num_reqs]
                if batch.num_reqs and not batch.has_prefill and (scheduled == 1).all() and (past > 0).all():
                    size = tables.block_sizes[0]
                    lengths = (past + 1).tolist()
                    rows = [physical[int(i)][: (length + size - 1)//size]
                            for i, length in zip(batch.idx_mapping_np, lengths)]
                    self._attention_sim_decode_pages = dict(lengths=lengths, rows=rows, page_size=size)
                    if capture_bucket:
                        self._attention_sim_decode_pages["graph_batch"] = batch.num_tokens_after_padding
                return result

            tables.append_block_ids = append_with_pages
            runner.prepare_attn = prepare_v2
            return
        prepare = runner._prepare_inputs

        def prepare_with_pages(scheduler_output, num_scheduled_tokens):
            result = prepare(scheduler_output, num_scheduled_tokens)
            batch = runner.input_batch
            count = batch.num_reqs
            past = batch.num_computed_tokens_cpu[:count]
            if count and (num_scheduled_tokens[:count] == 1).all() and (past > 0).all():
                table = batch.block_table[0]
                # The copied CPU lengths include the current query token.
                lengths = (past + 1).tolist()
                cpu = table.get_cpu_tensor()
                rows = [cpu[i, : (length + table.block_size - 1)//table.block_size].tolist()
                        for i, length in enumerate(lengths)]
                self._attention_sim_decode_pages = dict(lengths=lengths, rows=rows, page_size=table.block_size)
            return result

        runner._prepare_inputs = prepare_with_pages

    def attention_sim_last_decode_pages(self):
        return self._attention_sim_decode_pages


def run(rows, out, repeat, raw, retry_errors=False, audit_fast_start=False, capture_pages=False):
    out.mkdir(parents=True, exist_ok=True)
    trace_dir = out / "traces"
    with engine(rows[0], rows, trace_dir, audit_fast_start=audit_fast_start) as llm:
        cfg = llm.llm_engine.vllm_config
        specs = llm.collective_rpc("attention_sim_cache_specs")
        if capture_pages:
            llm.collective_rpc("attention_sim_enable_decode_pages", args=(rows[0]["kind"] == "mla_paged",))
        for case in rows:
            key = str(case["id"])
            record = out / f"{key}.json"
            if record.exists() and not (
                retry_errors and "error" in json.loads(record.read_text())
            ):
                continue
            b, q, p = (case[k] for k in ("b", "q", "p"))
            n = 8 if case.get("draft_tokens") else 2 if case["phase"] == "decode" else 1
            length = p if n == 2 else q + p
            prompts = [
                {"prompt_token_ids": [2 + (j + 37 * i) % 1000 for j in range(length)]}
                for i in range(b)
            ]
            if case.get("draft_tokens"):
                prompts = [
                    {"prompt_token_ids": [(j + 37 * i) % 1024 for j in range(p)]}
                    for i in range(b)
                ]
            results = []
            pages = []
            try:
                for r in range(-1, repeat):
                    if cfg.cache_config.enable_prefix_caching:
                        llm.reset_prefix_cache()
                        if case["phase"] == "chunk":
                            # Sparse/compressed groups can leave their last
                            # aligned block out of the cache for a one-token
                            # continuation. Prime with a divergent suffix
                            # while sharing exactly the requested prefix.
                            if case["kind"] in {"dsa", "v4", "v41"}:
                                suffix = [0] * min(256, cfg.model_config.max_model_len - p - 1)
                                primer = [{"prompt_token_ids": x["prompt_token_ids"][:p] + suffix}
                                          for x in prompts]
                            else:
                                primer = [{"prompt_token_ids": x["prompt_token_ids"][:p + 1]}
                                          for x in prompts]
                            batch(
                                llm,
                                primer,
                                1,
                            )
                    if r >= 0:
                        existing = set(trace_dir.rglob("*.pt.trace.json.gz"))
                        llm.start_profile(profile_prefix=f"case-{key}-{r}")
                    try:
                        batch(llm, prompts, n)
                    finally:
                        if r >= 0:
                            llm.stop_profile()
                    if r < 0:
                        continue
                    paths = sorted(
                        set(trace_dir.rglob("*.pt.trace.json.gz")) - existing
                    )
                    if len(paths) != (2 if case["kind"] in ("dcp", "pcp") else 1):
                        raise ValueError(f"unexpected worker rank count {len(paths)}")
                    results.append(
                        [inspect_trace(path, case, diagnostic=raw, capture_pages=capture_pages) for path in paths]
                    )
                    if capture_pages:
                        snapshots = llm.collective_rpc("attention_sim_last_decode_pages")
                        if len(snapshots) != 1 or not snapshots[0] or snapshots[0]["lengths"] != [p+1]*b:
                            raise ValueError("the observed CPU block table is not from the measured decode step")
                        pages.append(snapshots[0])
                    if not raw:
                        for path in paths:
                            path.unlink()
                row = {
                    "case": case,
                    "vllm": "0.32.0",
                    "page_size": cfg.cache_config.block_size,
                    "capture_max_length": cfg.model_config.max_model_len,
                    "graph_mode": str(cfg.compilation_config.cudagraph_mode),
                    "audit_fast_start": audit_fast_start,
                    "layer_cache_specs": specs,
                    "samples": results,
                }
                if capture_pages:
                    row["decode_pages"] = pages
            except (RuntimeError, ValueError) as error:
                row = {"case": case, "error": str(error)}
            record.unlink(missing_ok=True)
            persist(record, row)
            print("WORKER", key, row.get("error", "ok"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("cohort")
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--audit-fast-start", action="store_true")
    p.add_argument("--retry-errors", action="store_true")
    a = p.parse_args()
    cohorts = set(a.cohort.split(","))
    rows = [
        r for r in json.loads(a.panel.read_text())["rows"] if r["cohort"] in cohorts
    ]
    if not rows or a.repeats < 1:
        p.error("choose a populated cohort and a positive repeat count")
    if a.audit_fast_start and not a.diagnostic:
        p.error("fast-start runs are route diagnostics only")
    if any(r.get("draft_tokens") for r in rows) and not a.diagnostic:
        p.error("speculative dispatch runs are route diagnostics only")
    if not a.diagnostic and any(
        r["kind"] not in TIMED_CORES or (r["kind"] == "kda" and r["phase"] != "decode")
        for r in rows
    ):
        p.error("choose --diagnostic for a route without a calibrated core boundary")
    if (
        len(
            {
                (
                    r["kind"],
                    r.get("kv_heads"),
                    r.get("cache"),
                    r.get("ratio"),
                    r.get("mixed"),
                    r.get("cache_block_size"),
                    r.get("heads"),
                    r.get("capture_max_length"),
                    r.get("draft_tokens"),
                )
                for r in rows
            }
        )
        != 1
    ):
        p.error("cohorts must use one model and backend configuration")
    run(rows, a.output, a.repeats, a.diagnostic, a.retry_errors, a.audit_fast_start)


if __name__ == "__main__":
    main()
