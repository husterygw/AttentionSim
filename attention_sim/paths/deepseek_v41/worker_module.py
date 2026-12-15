"""V4.1 Flash attention module over the audited B200 FULL decode schedule."""

from dataclasses import replace
from math import ceil

from attention_sim.ir.resource import (
    KernelPlan,
    PhysicalOp,
    Resource,
    ResourceDemand,
    Workgroup,
)
from attention_sim.paths.deepseek_v41 import decode as core
from attention_sim.paths.deepseek_v41 import indexer
from attention_sim.solvers.resource import solve

DIMENSIONS = {
    "hidden": 5120,
    "q_rank": 1280,
    "o_rank": 1024,
    "heads": 64,
    "o_groups": 8,
    "index_heads": 32,
    "candidate_blocks": 2048,
    "candidate_block_size": 8,
    "quant_block": [1, 32],
    "capture_max_length": 24576,
    "rms_epsilon": 1e-20,
    "backend": core.BACKEND,
}


def route(d, mode):
    if d.ratio == 0:
        return "swa"
    if d.ratio == 2 and mode == "full":
        return "c2_full_publish" if any(p % 2 for p in d.past) else "c2_full_state"
    return f"c{d.ratio}_{mode}"


def parse(spec, graph_batches):
    if (
        spec.get("boundary"),
        spec.get("execution"),
        spec.get("target_spec", "b200"),
        spec.get("device", "b200"),
        spec.get("hidden_size", 5120),
        spec.get("q_lora_rank", 1280),
        spec.get("o_lora_rank", 1024),
        spec.get("capture_max_length", 24576),
    ) != ("module", "vllm_worker", "b200", "b200", 5120, 1280, 1024, 24576):
        raise ValueError("requires the audited B200 V4.1 Flash FULL decode dimensions")
    mode = spec.get("mode", "swa")
    clean = [{k: v for k, v in row.items() if k != "candidate_blocks"} for row in spec["requests"]]
    module_fields = ("mode", "device", "hidden_size", "q_lora_rank", "o_lora_rank", "capture_max_length")
    lower = {k: v for k, v in spec.items() if k not in module_fields}
    d = core.shape(dict(lower, boundary="core", requests=clean), graph_batches)
    if (
        min(d.past) < 1
        or d.cache != "hot"
        or mode not in {0: ("swa",), 1: ("full", "reindex", "reuse"), 2: ("full", "reuse")}[d.ratio]
    ):
        raise ValueError("unsupported V4.1 layer role or graph residency mode")
    ix = None
    if d.ratio and mode != "reuse":
        requests = [{"id": row["id"], "past_tokens": row["past_tokens"]} for row in clean]
        if mode == "reindex":
            for req, given in zip(requests, spec["requests"], strict=True):
                n = ceil((req["past_tokens"] + 1) / indexer.BLOCK)
                req["candidate_blocks"] = given.get("candidate_blocks", list(range(n)))
        ix = indexer.shape(
            {
                "family": "deepseek_v41",
                "boundary": "indexer",
                "compress_ratio": d.ratio,
                "mode": mode,
                "requests": requests,
            }
        )
        extra = d.graph_batch - len(d.past)
        if extra:
            ix = replace(
                ix,
                lengths=ix.lengths + (0,) * extra,
                candidates=ix.candidates + ((),) * extra,
                selected=ix.selected + ((),) * extra,
            )
    return d, mode, ix


def schedule(service, mode, gaps, *, serial=False):
    nodes = []

    def add(key, stream="main", after=()):
        nodes.append(
            PhysicalOp(
                key, key, key, ResourceDemand(stream, service.get(key, gaps.get(key, 0.0)), "us"), after
            )
        )
        return key

    input_qkv = add("input_qkv")
    inputs = [input_qkv]
    if mode == "full":
        inputs.append(add("compressor_projection", "aux0", (inputs[-1],) if serial else ()))
    if mode in ("full", "reindex"):
        inputs.append(add("input_index_weight", "aux1", (inputs[-1],) if serial else ()))
    inp = add("input_join", after=tuple(inputs)) if len(inputs) > 1 else input_qkv
    norm = add("norm", after=(add("input_context", after=(inp,)),))
    query = add("query", after=(norm,))
    swa = add("swa", after=(query,))
    prep = [swa]
    if mode == "full":
        prep.append(add("save", "aux0", (swa,) if serial else (norm,)))
    ready = add("query_join", after=tuple(prep)) if len(prep) > 1 else swa
    if mode == "full":
        writer = add("main_store", "aux0", (ready,))
        wk = add("wk", after=(writer if serial else ready,))
        index_store = add("index_store", after=(wk,))
        iq = add("index_q", after=(index_store,))
        ready = add("publication_join", after=(writer, iq))
    elif mode == "reindex":
        ready = add("index_q", after=(ready,))
    ready = add("prepare_context", after=(ready,))
    if mode in ("full", "reindex"):
        ready = add("index_to_core", after=(add("indexer", after=(ready,)),))
    head = add("core", after=(ready,))
    grouped = add("output_grouped", after=(head,))
    projection = add("output_join", after=(add("output_b", after=(grouped,)),))
    add("output_context", after=(projection,))
    plan = KernelPlan(
        "v41_worker_layer",
        tuple(Resource(x, "us") for x in ("main", "aux0", "aux1")),
        tuple(Workgroup(n.id, n.label) for n in nodes),
        tuple(nodes),
    )
    return nodes, solve(plan)


def predict(spec, hw, *, trace=False):
    from attention_sim.paths.deepseek_v41 import resources

    return resources.predict(spec, hw, trace=trace)
