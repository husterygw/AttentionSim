"""Capture only the native DSA indexer kernels from the default vLLM worker."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

from attention_sim.hardware.loader import digest
from harness.collect import worker_attention as worker
from harness.native import persist, sha
from harness.validation.mla_eval import verified


GRAPH_MODE = "FULL_AND_PIECEWISE"
PILOT_SHAPES = ((1, 128), (1, 1024), (1, 1025), (1, 1536), (1, 2048), (1, 2049), (1, 4096), (1, 4097), (4, 1024))
STAGES = ("gather", "scan", "topk")


def classify(kernel):
    if "cp_gather_indexer_k_quant_cache_kernel" in kernel:
        return "gather"
    if "sm100_mqa_logits<" in kernel:
        return "scan"
    if "topKPerRowPrefill<" in kernel:
        return "topk"
    return None


def inspect(path, b, n):
    _, steps, partitions = worker.gpu_events(path)
    if len(steps) != 1 or steps[-1][0] != (b, b * n, 0, 0):
        raise ValueError(f"expected one first-prompt step at {(b, n)}; observed {[step[0] for step in steps]}")
    operations, graphs = partitions[-1]
    known = [(classify(op["name"]), op) for op in operations]
    known = [(label, op) for label, op in known if label]
    if [stage for stage, _ in known] != list(STAGES) * (len(known) // 3):
        raise ValueError(f"unrecognized indexer dependency order at {(b, n)}")
    sparse = any("sparse_attn_fwd" in r["name"] for r in operations)
    masked = any("scatter_topk" in r["name"] for r in operations)
    dense = any("flash_fwd" in r["name"] for r in operations)
    if sparse == dense or (masked and not dense):
        raise ValueError(f"unrecognized main attention route at {(b, n)}")
    route = "masked_mha" if masked else "dense_mha" if dense else "sparse_mqa"
    traces = worker.activity([op for _, op in known]) if known else dict(busy_us=0., span_us=0., timeline=[])
    amounts = {stage: sum(op["dur"] for label, op in known if label == stage) for stage in STAGES}
    chunks = []
    for stage, op in known:
        if stage != "topk":
            continue
        queries = worker.launch_geometry(op)["grid"][0]
        size, remainder = divmod(queries, n)
        if remainder:
            raise ValueError(f"worker split inside a request at {(b, n, queries)}")
        chunks.append(size)
    if chunks and sum(chunks) != b:
        raise ValueError(f"worker indexer has {chunks} requests for batch {b}")
    return dict(main=route, chunks=chunks, graph_launches=graphs, stage_us=amounts, **traces)


def pilot(work, out):
    rows = []
    for b, n in PILOT_SHAPES:
        key = f"dsa-b{b}-n{n}"
        record = json.loads((work / f"{key}.json").read_text())
        if record.get("graph_mode") != GRAPH_MODE or record.get("page_size") != 64:
            raise ValueError("worker pilot did not use the intended default prefill configuration")
        trace, = (work / "traces").rglob(f"case-{key}-0*.pt.trace.json.gz")
        rows.append(dict(shape=[b, n], native=inspect(trace, b, n)))
    doc = dict(vllm="0.32.0", graph_mode=GRAPH_MODE, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


def collect(lock, budget, work, out):
    from harness.validation.dsa_resource import require_b200

    frozen = verified(lock)
    cases = [c for c in frozen["rows"] if c["budget"] == budget]
    if not cases:
        raise ValueError(f"no frozen cases for logits budget {budget}")
    uses = [dict(id=c["id"], kind="dsa", phase="prefill", b=c["shape"][0], q=c["shape"][1], p=0,
                 cache_block_size=64) for c in cases]
    trace_dir = work / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    metadata = require_b200()
    with patch.dict(os.environ, VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=str(budget)), worker.engine(uses[0], uses, trace_dir) as llm:
        config = llm.llm_engine.vllm_config
        if str(config.compilation_config.cudagraph_mode) != GRAPH_MODE or config.cache_config.block_size != 64:
            raise ValueError("DSA prefill capture requires the native default graph mode and 64-row pages")
        rows = []
        for case in cases:
            b, n = case["shape"]
            prompts = [{"prompt_token_ids": [2 + (j + 37 * i) % 1000 for j in range(n)]} for i in range(b)]
            worker.batch(llm, prompts, 1)
            samples = []
            for repeat in range(3):
                existing = set(trace_dir.rglob("*.pt.trace.json.gz"))
                llm.start_profile(profile_prefix=f"{case['id']}-{repeat}")
                try:
                    worker.batch(llm, prompts, 1)
                finally:
                    llm.stop_profile()
                trace, = set(trace_dir.rglob("*.pt.trace.json.gz")) - existing
                samples.append(inspect(trace, b, n))
                trace.unlink()
            rows.append(dict(id=case["id"], shape=case["shape"], budget=budget, samples=samples))
            print(case["id"], samples[0]["main"], samples[0]["chunks"], round(median(s["busy_us"] for s in samples), 3), flush=True)
    doc = dict(metadata, forecast_id=frozen["id"], collector=sha(__file__), graph_mode=GRAPH_MODE, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


def numerical(lock, out):
    from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, module
    from harness.validation.dsa_resource import require_b200

    f = verified(lock)
    notes = require_b200()
    rows = []
    with module.runtime() as config:
        runner = Runner(config)
        for row in f["rows"]:
            b, n = row["shape"]
            with patch.dict(os.environ, VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=str(row["budget"])):
                case = Case(runner, b, n, 77021 + 137 * b + n)
                with case.context("eager"):
                    case.prepared()
                    calls = case.stages()
                    verified_ids = case.verify(calls)
            stages = defaultdict(int)
            for stage, _ in calls:
                stages[stage] += 1
            chunks = [len(ch.block_table) for ch in case.index.prefill.chunks] if calls else []
            rows.append(dict(id=row["id"], chunks=chunks, verification=verified_ids, main=case.main_route, stages=stages))
            print(row["id"], chunks, verified_ids["rows"], flush=True)
    doc = dict(notes, forecast_id=f["id"], rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    pilot_parser = sub.add_parser("pilot")
    pilot_parser.add_argument("work", type=Path)
    for action in ("collect", "numeric"):
        command = sub.add_parser(action)
        command.add_argument("lock", type=Path)
        if action == "collect":
            command.add_argument("budget", type=int)
            command.add_argument("work", type=Path)
    for command in (pilot_parser, *[sub.choices[key] for key in ("collect", "numeric")]):
        command.add_argument("out", type=Path)
    a = p.parse_args()
    if a.action == "pilot":
        pilot(a.work, a.out)
    elif a.action == "collect":
        collect(a.lock, a.budget, a.work, a.out)
    else:
        numerical(a.lock, a.out)
