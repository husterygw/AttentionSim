"""B200 V4.0 FlashMLA decode from a worker attention layer's input to output."""

from bisect import bisect_left
from dataclasses import asdict
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.deepseek_v4 import compressor as v4_compressor
from attention_sim.paths.deepseek_v4 import csa as v4_csa
from attention_sim.paths.deepseek_v4 import csa_indexer as v4_csa_indexer
from attention_sim.paths.deepseek_v4 import decode as v4_decode
from attention_sim.paths.dsa import decode_indexer as dsa_indexer
from attention_sim.solvers.resource import solve

PROFILE = "v4_projection.json"
CAPTURE_MAX = 8192
GROUPS, GROUP_N, GROUP_K = 8, 1024, 4096
LINEAR = {
    "input_qkv": ("fp8_block", 1536, 4096),
    "query_projection": ("fp8_block", 32768, 1024),
    "output_projection": ("fp8_block", 4096, 8192),
    "index_query": ("fp8_block", 8192, 1024),
    "main_gate": ("bf16", 2048, 4096),
    "index_gate": ("bf16", 512, 4096),
    "index_weight": ("bf16", 64, 4096),
}


def parse(spec):
    fields = dict(spec)
    variant = fields.get("variant")
    if (fields.pop("execution", None) != "vllm_worker" or fields.pop("boundary", None) != "module"
            or variant not in ("swa", "csa", "hca")
            or fields.pop("projection_dtype", "fp8_block") != "fp8_block"):
        raise ValueError("requires the V4.0 B200 TP1 FP8-block worker decode module")
    case = v4_decode.shape(dict(fields, boundary="core", variant="swa"))
    if case.cache != "hot" or min(case.past) < 1 or max(case.past) >= CAPTURE_MAX - 1:
        raise ValueError("requires hot worker decode with past lengths between 1 and 8190")
    return variant, case.past



def resources(hw):
    from attention_sim.microarch.projections import worker_profile

    d = v4_decode.load_decode_profile(hw)
    scan = dsa_indexer.load_indexer_profile(hw)
    return dict(decode=d, csa=v4_csa.load_csa_profile(hw, d),
                indexer=v4_csa_indexer.load_profile(hw, scan),
                compression=v4_compressor.load_profile(hw), gemm=worker_profile())


def services(variant, past, m, models, params):
    from gemm_sim import predict_projection

    gemm = models["gemm"]
    r = gemm["parameters"]
    launch = r["launch"]
    vector = launch + r["vector"]
    work = {}
    for name, (dtype, n, k) in LINEAR.items():
        if variant == "swa" and name not in ("input_qkv", "query_projection", "output_projection"):
            continue
        gate = name in ("main_gate", "index_gate")
        problem = dict(m=m, n=n, k=k, dtype=dtype,
                       out_dtype="fp32" if gate else "bf16",
                       activation="dynamic" if dtype == "fp8_block" else "prepared",
                       split_k=4 if dtype == "bf16" and n <= 512 else 1)
        work[name] = predict_projection(problem, gemm)["us"]
    work["grouped_projection"] = predict_projection(
        dict(m=m, n=GROUP_N, k=GROUP_K, groups=GROUPS, dtype="fp8_block"), gemm
    )["us"]
    work["rmsnorm"] = vector
    # Separate rotary transform and fused window update. The single-row
    # launch executes a whole vector block even when the final tile is short.
    work["window_update"] = launch + max(r["vector"], m * 64 * 512 * 4 / min(r["l2_peak"], ceil(m/8) * r["l2_one"]))
    work["inverse_rope"] = launch + max(r["vector"], m * 64 * 512 * 4 / r["hbm_peak"])
    # Incremental refills relative to a resident leaf. Activation tensors
    # remain in L2. Do not add another cache penalty inside GemmSim.
    miss = params["refill_fraction"] / r["hbm_peak"]
    work["query_projection"] += (32768 + (8192 if variant == "csa" else 0)) * 1024 * miss
    work["output_projection"] += (GROUP_K * GROUP_N * GROUPS + 4096 * 8192) * miss
    if variant == "csa":
        work["index_rope"] = vector
        for key, route in (("main_compressor", "csa_main"), ("index_compressor", "csa_index")):
            g = v4_compressor.geometry(route, past)
            # Both stores execute guards. Only a completed compression window
            # issues the dependent state reduction and cache publication.
            work[key] = 2 * vector
            if g["committed"]:
                commit = models["compression"]["routes"][route]["commit"]
                work[key] += commit["overlapping_window_us" if max(g["state_read_rows"]) == 8 else "first_window_us"]
        ix = v4_csa_indexer.geometry(past, gemm["sm"])
        traffic = v4_csa_indexer.payload(ix)
        active = max(1, ix["active_scan_ctas"])
        scan = max(ix["issued_tensor_flops"] * gemm["sm"] / (active * r["bf16"]),
                   sum(traffic[k] for k in ("requested_index_cache_bytes", "logits_tile_bytes", "q_weight_bytes"))
                   / min(r["l2_peak"], active * r["l2_one"]))
        selector = models["indexer"]["selector"][v4_csa_indexer.selector_group(ix["topk_kernel"])]
        # This worker is limited to 8190 past tokens (at most 2047 candidates).
        # Below Top-K the selector only copies, otherwise one histogram pass.
        select = vector + (selector[1] if max(ix["candidates"]) > v4_csa_indexer.TOPK else 0)
        work["indexer"] = launch + vector + scan + select + r["join"]
    return work


def estimate(variant, past, hw, p, models, *, trace=False):
    b = len(past)
    m = p["capture_sizes"][bisect_left(p["capture_sizes"], b)]
    padded = past + (-1,) * (m - b)
    case = v4_decode.Decode("swa", padded)
    work = services(variant, past, m, models, p["services"])
    rates = models["gemm"]["parameters"]
    hw = dict(hw, worker_rates=rates)
    join = rates["join"]
    nodes = []

    def add(name, us, stream, deps=()):
        nodes.append(PhysicalOp(name, name, stream, ResourceDemand(name, us, "us"), tuple(deps)))
        return name

    if variant == "swa":

        a = add("input_qkv", work["input_qkv"], "main")
        normal = add("rmsnorm", work["rmsnorm"], "main", (a,))
        query = add("query_projection", work["query_projection"], "main", (normal,))
        prepared = add("window_update", work["window_update"], "main", (query,))
        core = v4_decode.estimate(case, hw, models["decode"])
    else:
        input_deps = tuple(add(name, work[name], stream) for name, stream in
                           (("input_qkv", "main"), ("main_gate", "aux1"),
                            ("index_gate", "aux2"), ("index_weight", "aux3")))
        wait_us = 3 * join
        joined = add("input_resource_wait", wait_us, "main", input_deps)
        normal = add("rmsnorm", work["rmsnorm"], "main", (joined,))
        query = add("query_projection", work["query_projection"], "main", (normal,))
        win = add("window_update", work["window_update"], "main", (query,))
        main = add("main_compressor", work["main_compressor"], "aux2", (normal,))
        idx = add("index_compressor", work["index_compressor"], "aux3", (normal,))
        iq = add("index_query", work["index_query"], "aux1", (normal,))
        ir = add("index_rope", work["index_rope"], "aux1", (iq,))
        wait = add("prepare_resource_wait", 3 * join, "main", (win, main, idx, ir))
        prepared = add("indexer", work["indexer"], "main", (wait,))
        indices = tuple(v4_csa.private_selection(n, i) for i, n in enumerate(padded))
        selection = v4_csa.Case(case, indices, "synthetic_private_random")
        mapping = dict(models["csa"], map_us=rates["launch"] + rates["vector"])
        core = v4_csa.estimate(selection, hw, models["decode"], mapping)

    ready = add("core", core["latency_us"], "main", (prepared,))
    rotated = add("inverse_rope", work["inverse_rope"], "main", (ready,))
    grouped = add("grouped_projection", work["grouped_projection"], "main", (rotated,))
    add("output_projection", work["output_projection"], "main", (grouped,))
    groups = tuple(Workgroup(k, "cuda_stream") for k in dict.fromkeys(op.workgroup for op in nodes))
    rt = solve(KernelPlan("v4_flash_worker_decode_module", tuple(Resource(op.id, "us") for op in nodes), groups, tuple(nodes)))
    intervals = rt.intervals
    service = dict(input_projection=intervals["rmsnorm"].start_us, rmsnorm=work["rmsnorm"],
                   prepare=intervals[prepared].end_us - intervals["rmsnorm"].end_us,
                   core=core["latency_us"], output_projection=rt.makespan_us - intervals["core"].end_us)
    return dict(status="estimated", family="deepseek_v4", variant=variant, phase="decode", boundary="module",
                execution="vllm_worker", scope="hot_native_layer_cuda_graph_worker_metadata",
                latency_us=rt.makespan_us, batch=b, graph_batch=m, service_us=service,
                stages_us={op.id: op.demand.quantity for op in nodes},
                new_compressed_records=sum((n + 1) % 4 == 0 for n in past) if variant == "csa" else 0,
                history_records=core["geometry"]["compressed"] if variant == "csa" else core["geometry"]["window"],
                grouped_gemm=dict(groups=GROUPS, m=m, n=GROUP_N, k=GROUP_K,
                                  logical_flops=2 * GROUPS * m * GROUP_N * GROUP_K),
                profile_id=p["id"], hardware_profile_id=hw["id"], gemm_profile_id=models["gemm"]["id"],
                **({"trace": [dict(stage=op.id, stream=op.workgroup, **asdict(intervals[op.id])) for op in nodes]}
                   if trace else {}))


def predict(spec, hw, *, trace=False):
    try:
        variant, past = parse(spec)
        if variant == "hca":
            return dict(status="unsupported", reason="default vLLM 0.32 FULL replay has no verified HCA cache publication")
        models = resources(hw)
        p = read_profile(PROFILE)
        if p["gemm_id"] != models["gemm"]["id"] or p["base_id"] != hw["id"] or any(p["dependencies"][k] != v["id"] for k,v in models.items() if k != "gemm"):
            raise ValueError("incompatible V4.0 worker profiles")
        if variant not in p["verified_variants"]:
            return dict(status="unsupported", reason="V4.0 module has no passing local worker validation")
        return estimate(variant, past, hw, p, models, trace=trace)
    except (AttributeError, ImportError, KeyError, TypeError, ValueError) as exc:
        return dict(status="unsupported", reason=str(exc))
