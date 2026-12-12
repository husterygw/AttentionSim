"""V4.1 Flash attention module over the audited B200 FULL decode schedule."""

from dataclasses import asdict, replace
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.deepseek_v41 import compressor, indexer
from attention_sim.paths.deepseek_v41 import decode as core
from attention_sim.solvers.resource import solve

PROFILE = "v41_module_resource.json"
LOCAL = ("input_qkv", "norm", "query", "swa", "input_index_weight", "index_q", "output_grouped", "output_b")
DIMENSIONS = dict(hidden=5120, q_rank=1280, o_rank=1024, heads=64, o_groups=8, index_heads=32,
                  candidate_blocks=2048, candidate_block_size=8, quant_block=[1, 32],
                  capture_max_length=24576, rms_epsilon=1e-20, backend=core.BACKEND)


def route(d, mode):
    if d.ratio == 0:
        return "swa"
    if d.ratio == 2 and mode == "full":
        return "c2_full_publish" if any(p % 2 for p in d.past) else "c2_full_state"
    return f"c{d.ratio}_{mode}"


def parse(spec, graph_batches):
    if (spec.get("boundary"), spec.get("execution"), spec.get("target_spec", "b200"), spec.get("device", "b200"),
        spec.get("hidden_size", 5120), spec.get("q_lora_rank", 1280), spec.get("o_lora_rank", 1024),
        spec.get("capture_max_length", 24576)) != (
        "module", "vllm_worker", "b200", "b200", 5120, 1280, 1024, 24576
    ):
        raise ValueError("requires the audited B200 V4.1 Flash FULL decode dimensions")
    mode = spec.get("mode", "swa")
    clean = [{k: v for k, v in row.items() if k != "candidate_blocks"} for row in spec["requests"]]
    module_fields = ("mode", "device", "hidden_size", "q_lora_rank", "o_lora_rank", "capture_max_length")
    lower = {k: v for k, v in spec.items() if k not in module_fields}
    d = core.shape(dict(lower, boundary="core", requests=clean), graph_batches)
    if min(d.past) < 1 or d.cache != "hot" or mode not in {0: ("swa",), 1: ("full", "reindex", "reuse"), 2: ("full", "reuse")}[d.ratio]:
        raise ValueError("unsupported V4.1 layer role or graph residency mode")
    ix = None
    if d.ratio and mode != "reuse":
        requests = [dict(id=row["id"], past_tokens=row["past_tokens"]) for row in clean]
        if mode == "reindex":
            for req, given in zip(requests, spec["requests"], strict=True):
                n = ceil((req["past_tokens"]+1)/indexer.BLOCK)
                req["candidate_blocks"] = given.get("candidate_blocks", list(range(n)))
        ix = indexer.shape(dict(family="deepseek_v41", boundary="indexer", compress_ratio=d.ratio,
                                mode=mode, requests=requests))
        extra = d.graph_batch-len(d.past)
        if extra:
            ix = replace(ix, lengths=ix.lengths+(0,)*extra,
                         candidates=ix.candidates+((),)*extra, selected=ix.selected+((),)*extra)
    return d, mode, ix


def profiles(hw):
    c = core.load_profile(hw)
    i = read_profile(indexer.PROFILE)
    w = read_profile(compressor.PROFILE)
    if any(p["base_id"] != hw["id"] for p in (c, i, w)):
        raise ValueError("V4.1 component profiles use different hardware records")
    return dict(core=c, indexer=i, compressor=w)


def features(m):
    return 1., m/32.


def times(d, mode, ix, hw, p, parts):
    m, r = d.graph_batch, d.ratio
    local = {k: sum(a*b for a, b in zip(v, features(m), strict=True)) for k, v in p["local"].items()}
    tail = core.estimate(replace(d, cache=p["core_cache"]), hw, parts["core"])
    service = dict(local)
    service["core"] = tail["latency_us"]
    if ix is not None:
        score = indexer.estimate(ix, hw, parts["indexer"])
        service["indexer"] = score["latency_us"]+p["index_context_us"]
    if mode == "full":
        c = compressor.Compressor(r, d.past, m)
        stages = compressor.estimate(c, hw, parts["compressor"])["service_us"]
        service.update({k: stages[k] for k in compressor.STAGES})
        service["compressor_projection"] = sum(a*b for a, b in zip(p["compressor_projection"][str(r)], features(m), strict=True))
    context = p.get("context", {})
    service.update({key: context.get(key, 0.) for key in ("input_context", "prepare_context", "output_context")})
    if mode == "full" and r == 2 and any(x % 2 for x in d.past):
        service["prepare_context"] += context.get("c2_publication", 0.)
    return service, tail


def schedule(service, mode, gaps, *, serial=False):
    nodes = []

    def add(key, stream="main", after=()):
        nodes.append(PhysicalOp(key, key, key, ResourceDemand(stream, service.get(key, gaps.get(key, 0.)), "us"), after))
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
    plan = KernelPlan("v41_worker_layer", tuple(Resource(x, "us") for x in ("main", "aux0", "aux1")),
                      tuple(Workgroup(n.id, n.label) for n in nodes), tuple(nodes))
    return nodes, solve(plan)


def estimate(d, mode, ix, hw, p, parts, *, trace=False, serial=False):
    service, c = times(d, mode, ix, hw, p, parts)
    nodes, result = schedule(service, mode, p["gaps"], serial=serial)
    answer = dict(status="estimated", family="deepseek_v41", phase="decode", boundary="module",
                  route=route(d, mode), latency_us=result.makespan_us, batch=len(d.past), graph_batch=d.graph_batch,
                  service_us={n.id: result.intervals[n.id].end_us-result.intervals[n.id].start_us for n in nodes},
                  index_source=c["index_source"], geometry=c["geometry"], profile_id=p["id"],
                  scope="isolated_vllm_full_cuda_graph_attention_layer")
    if trace:
        answer["trace"] = [dict(stage=n.id, stream=n.demand.resource, deps=n.deps,
                                **asdict(result.intervals[n.id])) for n in nodes]
    return answer


def predict(spec, hw, *, trace=False):
    try:
        p, parts = read_profile(PROFILE), profiles(hw)
        if (p["kind"], p["base_id"], p["components"]) != (
                "b200_v41_worker_module", hw["id"], {k: v["id"] for k, v in parts.items()}):
            raise ValueError("incompatible V4.1 module profile")
        d, mode, ix = parse(spec, p["graph_batches"])
        if route(d, mode) not in p["verified_routes"]:
            raise ValueError("this module route has no passing independent validation")
    except (KeyError, IndexError, TypeError, ValueError, FileNotFoundError) as err:
        return dict(status="unsupported", reason=str(err))
    return estimate(d, mode, ix, hw, p, parts, trace=trace)
