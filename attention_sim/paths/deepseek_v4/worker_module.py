"""B200 V4.0 FlashMLA decode from a worker attention layer's input to output."""

from bisect import bisect_left
from dataclasses import asdict
from functools import lru_cache

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.deepseek_v4 import compressor as v4_compressor
from attention_sim.paths.deepseek_v4 import csa as v4_csa
from attention_sim.paths.deepseek_v4 import csa_indexer as v4_csa_indexer
from attention_sim.paths.deepseek_v4 import decode as v4_decode
from attention_sim.paths.dsa import decode_indexer as dsa_indexer
from attention_sim.solvers.resource import solve

PROFILE = "v4_worker_module.json"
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
LOCAL = ("rmsnorm", "window_update", "inverse_rope", "grouped_projection", "index_rope")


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


@lru_cache(maxsize=2)
def gemm_profile(dtype):
    from gemm_sim.hardware import load_profile

    return load_profile("library", "b200", precision=dtype)


@lru_cache(maxsize=4096)
def linear_core(name, m):
    from gemm_sim.registry import library_prediction

    dtype, n, k = LINEAR[name]
    base = gemm_profile(dtype)
    if dtype == "fp8_block":
        # Use the resident GEMM service from the common library model. The worker's
        # packed activation quantizer has its own measured single-kernel service.
        cache = base["cache"]
        base = dict(base, cache=dict(cache, fractions=[0.] * len(cache["ratios"])))
    result = library_prediction(dict(dtype=dtype, m=m, n=n, k=k), base)["prediction"]
    if dtype == "fp8_block":
        if result["leaf"] != "deep":
            raise ValueError("expected the verified FP8 block DeepGEMM leaf")
        return result["stages_us"]["scaled_gemm"]
    return result["us"]


def features(name, m, k=0):
    """Fixed per-CTA or per-row work for the matched worker primitives."""
    if name == "fp8_quant":
        return 1., m * k / (128 * 8192)
    if name in ("rmsnorm", "index_rope"):
        return (1.,)
    # Per output row, the window update processes 64 512-wide heads and one
    # packed record. The output transform runs 64 inverse rotations and packs FP8.
    # The single grouped launch processes 8 independent [M,1024,4096] GEMMs.
    return 1., m / 128


def lookup(coefficients, terms):
    return sum(a * b for a, b in zip(coefficients, terms, strict=True))


def isolated(m, p, variant):
    projected = {}
    for name, (dtype, _, k) in LINEAR.items():
        if variant == "swa" and name in ("index_query", "index_gate", "index_weight", "main_gate"):
            continue
        us = linear_core(name, m)
        if dtype == "fp8_block":
            us += lookup(p["local"]["fp8_quant"], features("fp8_quant", m, k))
        else:
            # Both compressor projections use BF16 input and FP32 output.
            group = "bf16_output" if name == "index_weight" else "fp32_output"
            us *= p["cublas_protocol"][group]
        projected[name] = us
    projected.update((name, lookup(p["local"][name], features(name, m))) for name in LOCAL
                     if variant == "csa" or name != "index_rope")
    return projected


def resources(hw):
    decode = v4_decode.load_decode_profile(hw)
    scan = dsa_indexer.load_indexer_profile(hw)
    return dict(decode=decode, csa=v4_csa.load_csa_profile(hw, decode), scan=scan,
                indexer=v4_csa_indexer.load_profile(hw, scan), compression=v4_compressor.load_profile(hw))


def dependency_ids(models):
    return {name: profile["id"] for name, profile in models.items()} | {
        "gemm_bf16": gemm_profile("bf16")["id"], "gemm_fp8_block": gemm_profile("fp8_block")["id"],
    }


def load_profile(hw, models, path=None):
    p = read_profile(PROFILE, path)
    if (p["kind"], p["base_id"], p["dependencies"]) != ("b200_v4_worker_module", hw["id"], dependency_ids(models)):
        raise ValueError("incompatible B200 V4.0 module resource profiles")
    return p


def compression_us(route, past, m, hw, profile):
    g = v4_compressor.geometry(route, past)
    g["batch"] = m  # launch checks cover the invalid padding, but readable states are from live requests
    terms = v4_compressor.terms(route, g, hw)
    active_terms = v4_compressor.terms(route, v4_compressor.geometry(route, past), hw)
    terms["state_update"] = active_terms["state_update"]  # invalid slots never write a state row
    coeffs = profile["routes"][route]
    return sum(v4_compressor.stage_service(t, coeffs[s]) for s, t in terms.items())


def parallel_parts(past, m, hw, p, models):
    d = isolated(m, p, "csa")
    input_nodes = tuple(d[k] for k in ("input_qkv", "main_gate", "index_gate", "index_weight"))
    writer = models["compression"]
    main = compression_us("csa_main", past, m, hw, writer)
    index = compression_us("csa_index", past, m, hw, writer)
    index_query = d["index_query"] + d["index_rope"]
    prepare_nodes = (d["query_projection"] + d["window_update"], main, index_query, index)
    return d, input_nodes, prepare_nodes


def parallel_work(nodes):
    return sum(nodes) - max(nodes)


def input_overlap_features(nodes, m):
    # The C4A weight/score branch's large-batch cuBLAS launch uses the
    # two-CTA schedule observed above the 64-row capture bucket.
    return parallel_work(nodes), float(m > 64)


def read_weights_us(stage, variant, hw):
    names = ("query_projection",) if stage == "prepare" else ("output_projection",)
    if stage == "prepare" and variant == "csa":
        names += ("index_query",)
    size = sum(LINEAR[n][1] * LINEAR[n][2] for n in names)
    if stage == "output":
        size += GROUPS * GROUP_N * GROUP_K
    sm = hw["inventory"]["sm_count"]
    return size / stream_rate(hw, "hbm", 32768, sm)


def publication_us(past, m, hw, models):
    guarded = tuple(p - ((p + 1) % 4 == 0) for p in past)
    profile = models["compression"]
    return (compression_us("csa_main", past, m, hw, profile)
            - compression_us("csa_main", guarded, m, hw, profile))


def estimate(variant, past, hw, p, models, *, trace=False):
    b = len(past)
    m = p["capture_sizes"][bisect_left(p["capture_sizes"], b)]
    padded = past + (-1,) * (m - b)
    case = v4_decode.Decode("swa", padded)
    nodes = []

    def add(name, us, stream, deps=()):
        nodes.append(PhysicalOp(name, name, stream, ResourceDemand(name, us, "us"), tuple(deps)))
        return name

    if variant == "swa":
        work = isolated(m, p, "swa")
        a = add("input_qkv", work["input_qkv"] + p["single_input_handoff_us"], "main")
        normal = add("rmsnorm", work["rmsnorm"], "main", (a,))
        query = add("query_projection", work["query_projection"], "main", (normal,))
        prepared = add("window_update", work["window_update"], "main", (query,))
        core = v4_decode.estimate(case, hw, models["decode"])
    else:
        work, inputs, prep = parallel_parts(past, m, hw, p, models)
        input_deps = tuple(add(name, work[name], stream) for name, stream in
                           (("input_qkv", "main"), ("main_gate", "aux1"),
                            ("index_gate", "aux2"), ("index_weight", "aux3")))
        wait_us = lookup(p["input_contention"], input_overlap_features(inputs, m))
        joined = add("input_resource_wait", wait_us, "main", input_deps)
        normal = add("rmsnorm", work["rmsnorm"], "main", (joined,))
        query = add("query_projection", work["query_projection"], "main", (normal,))
        win = add("window_update", work["window_update"], "main", (query,))
        main = add("main_compressor", prep[1], "aux2", (normal,))
        idx = add("index_compressor", prep[3], "aux3", (normal,))
        iq = add("index_query", work["index_query"], "aux1", (normal,))
        ir = add("index_rope", work["index_rope"], "aux1", (iq,))
        wait_us = parallel_work(prep) * p["prepare_contention"]
        commit_wait = publication_us(past, m, hw, models) * p["publication_contention"]
        refill = read_weights_us("prepare", variant, hw) * p["projection_refill_fraction"]
        wait = add("prepare_resource_wait", wait_us + commit_wait + refill, "main", (win, main, idx, ir))
        indexer = v4_csa_indexer.estimate(case, hw, models["scan"], models["indexer"])
        prepared = add("indexer", indexer["latency_us"] + p["indexer_handoff_us"], "main", (wait,))
        indices = tuple(v4_csa.private_selection(n, i) for i, n in enumerate(padded))
        selection = v4_csa.Case(case, indices, "synthetic_private_random")
        core = v4_csa.estimate(selection, hw, models["decode"], models["csa"])

    if variant == "swa":
        refill = read_weights_us("prepare", variant, hw) * p["projection_refill_fraction"]
        prepared = add("query_weight_refill", refill, "main", (prepared,))
    ready = add("core", core["latency_us"], "main", (prepared,))
    rotated = add("inverse_rope", work["inverse_rope"], "main", (ready,))
    grouped = add("grouped_projection", work["grouped_projection"], "main", (rotated,))
    output = add("output_projection", work["output_projection"], "main", (grouped,))
    refill = read_weights_us("output", variant, hw) * p["projection_refill_fraction"]
    add("output_weight_refill", refill, "main", (output,))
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
                profile_id=p["id"], hardware_profile_id=hw["id"],
                **({"trace": [dict(stage=op.id, stream=op.workgroup, **asdict(intervals[op.id])) for op in nodes]}
                   if trace else {}))


def predict(spec, hw, *, trace=False):
    try:
        variant, past = parse(spec)
        if variant == "hca":
            return dict(status="unsupported", reason="default vLLM 0.32 FULL replay has no verified HCA cache publication")
        models = resources(hw)
        p = load_profile(hw, models)
        if variant not in p["verified_variants"]:
            return dict(status="unsupported", reason="V4.0 module has no passing local worker validation")
        return estimate(variant, past, hw, p, models, trace=trace)
    except (AttributeError, ImportError, KeyError, TypeError, ValueError) as exc:
        return dict(status="unsupported", reason=str(exc))
