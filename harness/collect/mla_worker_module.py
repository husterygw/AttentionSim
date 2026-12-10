"""Collect one DeepSeek-V3 layer from real vLLM V1 worker inference steps."""

import argparse
import gzip
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from harness.native import persist

DIMS = {
    "architectures": ["DeepseekV3ForCausalLM"],
    "model_type": "deepseek_v3",
    "hidden_size": 7168,
    "num_hidden_layers": 1,
    "num_attention_heads": 128,
    "num_key_value_heads": 128,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "intermediate_size": 18432,
    "first_k_dense_replace": 3,
    "vocab_size": 1024,
    "num_nextn_predict_layers": 0,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 163840,
    "rope_theta": 10000,
    "rope_scaling": {
        "type": "yarn",
        "factor": 40,
        "beta_fast": 32,
        "beta_slow": 1,
        "original_max_position_embeddings": 4096,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    },
}
QUANT = {
    "fp8_block": {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "weight_block_size": [128, 128],
    },
    "nvfp4": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16},
}
EXECUTE = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
PAGE = re.compile(r"PagedKvDenseP(\d+)")
GEMM = re.compile(r"gemm|nvjet|gemv|cutlass.*(?:sm100|mm)", re.IGNORECASE)


def inspect_trace(path, case):
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    gpu = sorted(
        (e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
        key=lambda e: e["ts"],
    )
    executions = [
        tuple(map(int, match.groups()))
        for e in events
        if e.get("cat") == "user_annotation"
        if (match := EXECUTE.fullmatch(e["name"])) and any(map(int, match.groups()))
    ]
    expected = [
        (
            case["b"],
            case["b"] * (case["q"] if case["phase"] == "context" else case["p"]),
            0,
            0,
        )
    ]
    if case["phase"] == "generation":
        expected.append((0, 0, case["b"], case["b"]))
    if executions != expected:
        raise ValueError(f"unexpected schedules {executions}, expected {expected}")
    starts = [
        i
        for i, e in enumerate(gpu)
        if "embedding" in e["name"] and "rms_norm" in e["name"]
    ]
    if len(starts) != len(expected):
        raise ValueError(
            f"expected {len(expected)} compiled embedding boundaries, got {len(starts)}"
        )
    step = gpu[starts[-1] + 1 :]
    ff = next(
        (i for i, e in enumerate(step) if "fused_add_rms_norm" in e["name"]), None
    )
    if ff is None:
        raise ValueError("attention-to-FFN boundary missing")
    layer = step[:ff]
    cache = [i for i, e in enumerate(layer) if "concat_and_cache_mla" in e["name"]]
    if len(cache) != 1:
        raise ValueError("expected one MLA cache write")
    cache = cache[0]
    first_proj = next(
        (i for i, e in enumerate(layer[:cache]) if GEMM.search(e["name"])), None
    )
    if first_proj is None:
        raise ValueError("missing the input projection kernel")
    layer = layer[first_proj:]
    attn = [
        e["name"]
        for e in layer
        if ("fmha" in e["name"].lower() or "flashattentionforward" in e["name"].lower())
        and "fmhareduction" not in e["name"].lower()
    ]
    if len(attn) != 1:
        raise ValueError(f"expected one attention main kernel, got {attn}")
    if case["phase"] == "generation":
        match = PAGE.search(attn[0])
        if not match:
            raise ValueError("decode kernel does not expose its page layout")
        page = int(match[1])
        backend = "FLASHINFER_MLA"
    else:
        page = None
        backend = (
            "FLASH_ATTN"
            if "flashattentionforward" in attn[0].lower()
            else "TRTLLM_RAGGED"
        )
    if case["phase"] == "context" and (
        ("qkve4m3" in attn[0].lower()) != (case["compute"] == "fp8")
    ):
        raise ValueError("worker prefill query dtype differs from requested dtype")
    if case["phase"] == "generation" and (
        ("qkve4m3" in attn[0].lower()) != (case["cache"] == "fp8")
    ):
        raise ValueError("worker decode cache dtype differs from requested dtype")
    begin = layer[0]["ts"]
    end = begin
    busy = 0.0
    timeline = []
    for e in layer:
        timestamp, duration = e["ts"], e["dur"]
        stop = timestamp + duration
        busy += max(0.0, stop - max(end, timestamp))
        end = max(end, stop)
        timeline.append(
            {
                "kernel": e["name"],
                "start_us": timestamp - begin,
                "duration_us": duration,
                "stream": e.get("args", {}).get("stream"),
            }
        )
    replays = sum(e["name"] == "cudaGraphLaunch" for e in events)
    if case["phase"] == "generation" and not replays:
        raise ValueError("expected CUDA graph decode")
    return {
        "busy_us": busy,
        "span_us": end - begin,
        "page_size": page,
        "backend": backend,
        "graph_launches": replays,
        "schedule": executions,
        "timeline": timeline,
    }


def collect(rows, out, repeats, pages, cache_bytes=None):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    if vllm.__version__ != "0.32.0" or torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("requires the installed vLLM 0.32.0 on B200")
    first = rows[0]
    gemm, cache, compute = (first[k] for k in ("gemm", "cache", "compute"))
    requested_max = {c.get("capture_max_length") for c in rows}
    if len(requested_max) != 1:
        raise ValueError("cohort must share one worker capture bound")
    max_len = requested_max.pop() or max(c["p"] + c["q"] for c in rows) + 2
    max_seqs = max(c["b"] for c in rows)
    tokens = max(max(c["b"] * (c["p"] or c["q"]) for c in rows), max_len)
    cfg = dict(DIMS)
    if gemm != "bf16":
        cfg["quantization_config"] = QUANT[gemm]
    with TemporaryDirectory(prefix="mla-worker-model-") as folder:
        folder = Path(folder)
        (folder / "config.json").write_text(json.dumps(cfg))
        traces = folder / "profiler"
        llm = LLM(
            model=str(folder),
            skip_tokenizer_init=True,
            load_format="dummy",
            dtype="bfloat16",
            max_model_len=max_len,
            max_num_batched_tokens=tokens,
            max_num_seqs=max_seqs,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.30,
            enable_prefix_caching=False,
            kv_cache_dtype="fp8" if cache == "fp8" else "auto",
            attention_config={
                "mla_prefill_backend": "TRTLLM_RAGGED",
                "use_prefill_query_quantization": True,
            }
            if compute == "fp8"
            else None,
            profiler_config={
                "profiler": "torch",
                "torch_profiler_dir": str(traces),
                "ignore_frontend": True,
                "torch_profiler_with_stack": False,
            },
            **({"block_size": pages} if pages else {}),
            **({"kv_cache_memory_bytes": cache_bytes} if cache_bytes else {}),
        )
        config = llm.llm_engine.vllm_config
        actual_page = config.cache_config.block_size
        if config.compilation_config.mode != CompilationMode.VLLM_COMPILE:
            raise ValueError("worker compilation was disabled")
        if config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_AND_PIECEWISE:
            raise ValueError("unexpected worker CUDA graph mode")
        # Shape-specific warm-up before starting the profiler.
        for i, c in enumerate(rows):
            if (out / f"{i}.json").exists():
                continue
            n = 1 if c["phase"] == "context" else 2
            length = c["q"] if n == 1 else c["p"]
            prompts = [
                {"prompt_token_ids": [2 + (j + r) % 1000 for j in range(length)]}
                for r in range(c["b"])
            ]
            params = SamplingParams(
                temperature=0, max_tokens=n, ignore_eos=True, detokenize=False
            )
            new_traces = []
            for rep in range(-1, repeats):
                prefix = f"case-{i}-{rep}"
                if rep >= 0:
                    existing = set(traces.rglob("*.pt.trace.json.gz"))
                    llm.start_profile(profile_prefix=prefix)
                # Keep the native scheduler, but admit the whole uniform batch
                # before letting the engine take its first step.
                engine = llm.llm_engine.engine_core
                engine.call_utility("pause_scheduler", "keep", False)
                try:
                    llm.enqueue(prompts, params, use_tqdm=False)
                finally:
                    engine.call_utility("resume_scheduler")
                outputs = llm.wait_for_completion(use_tqdm=False)
                if rep >= 0:
                    llm.stop_profile()
                    produced = set(traces.rglob("*.pt.trace.json.gz")) - existing
                    if len(produced) != 1:
                        raise ValueError(
                            f"expected one worker trace, found {sorted(produced)}"
                        )
                    new_traces.append(produced.pop())
                if len(outputs) != c["b"] or any(
                    len(r.outputs[0].token_ids) != n for r in outputs
                ):
                    raise ValueError("unexpected worker response length")
            results = []
            for trace in new_traces:
                try:
                    t = inspect_trace(trace, c)
                except ValueError as error:
                    out.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(trace, out / trace.name)
                    persist(out / f"{i}.json", {"case": c, "error": str(error)})
                    results = []
                    break
                if t["page_size"] is not None and actual_page != t["page_size"]:
                    raise ValueError(
                        "worker cache config disagrees with the decode kernel"
                    )
                t["page_size"] = actual_page
                t["capture_max_length"] = max_len
                results.append(t)
                trace.unlink()
            if not results:
                continue
            persist(
                out / f"{i}.json",
                {
                    "case": c,
                    "vllm": vllm.__version__,
                    "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(),
                    "uuid": str(torch.cuda.get_device_properties(0).uuid),
                    "cudagraph_mode": config.compilation_config.cudagraph_mode.name,
                    "samples": results,
                },
            )
            print(
                "WORKER_CASE",
                i,
                c,
                [round(r["busy_us"], 3) for r in results],
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gemm", choices=("bf16", "fp8_block", "nvfp4"), required=True)
    parser.add_argument("--cache", choices=("bf16", "fp8"), required=True)
    parser.add_argument("--compute", default="bf16", choices=("bf16", "fp8"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--page-size", type=int)
    parser.add_argument("--cache-bytes", type=int)
    args = parser.parse_args()
    rows = [
        c
        for c in json.loads(args.panel.read_text())["rows"]
        if (c["gemm"], c["cache"], c["compute"])
        == (args.gemm, args.cache, args.compute)
    ]
    if not rows or args.repeats < 1:
        parser.error("expected cases and a positive repeat count")
    collect(rows, args.out, args.repeats, args.page_size, args.cache_bytes)


if __name__ == "__main__":
    main()
