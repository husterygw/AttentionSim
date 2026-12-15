"""Resource services for V4.1 FULL-graph single-token worker layers.

Rates are bytes or operations per microsecond. Geometry is independent of the
timing parameters so it can be reused across calibration, audits and targets.
"""

from dataclasses import asdict
from math import ceil, isfinite

from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v41 import compressor, decode, indexer
from attention_sim.paths.deepseek_v41 import worker_module as layer

PROFILE = "v41_resources.json"
FIELDS = {
    "rates": "hbm_one hbm_peak l2_one l2_peak bf16 mxfp8 scalar",
    "graph": "launch join",
    "projection": "split_k",
    "aux": "vector",
    "core": "first tile extra page exposure",
    "index": "scan select publish",
}
# (K, N, groups, extra kernels). Two MXFP8 activations need quantization;
# index_q includes the post-GEMM conversion. All other scales arrive prepared.
MX = {
    "input_qkv": (5120, 1792, 1, 1),
    "query": (1280, 32768, 1, 0),
    "index_q": (1280, 4096, 1, 1),
    "output_b": (8192, 5120, 1, 1),
    "output_grouped": (4096, 1024, 8, 0),
}


def load(hw):
    p = read_profile(PROFILE)
    if (
        p["base_id"] != hw["id"]
        or p["revision"] != decode.FLASHMLA_REVISION
        or set(p["parameters"]) != set(FIELDS)
    ):
        raise ValueError("incompatible V4.1 layer evidence")
    if p["parameters"]["core"]["exposure"] > 1:
        raise ValueError("unbounded HBM exposure")
    for group, fields in FIELDS.items():
        values = p["parameters"][group]
        if set(values) != set(fields.split()) or not all(
            isfinite(x) and (x > 0 if group == "rates" else x >= 0) for x in values.values()
        ):
            raise ValueError("invalid resource parameters")
    return p


def index_work(ix, sm, layout, rates):
    # Reuse indexer launch and workspace geometry, never its timing coefficients.
    hw = {
        "inventory": {"sm_count": sm},
        "memory": {"l2": {"32768": {"1": rates["l2_one"], str(sm): rates["l2_peak"]}}},
    }
    g = indexer.geometry(ix, hw, layout)
    del g["scan_l2_us"]
    return g


def geometry(parsed, profile, inventory):
    d, mode, ix = parsed
    layout = profile["layouts"]
    r = str(d.ratio)
    w = decode.geometry(d, layout["core"][r])
    g = (
        index_work(ix, inventory["sm_count"], layout["index"][r], profile["parameters"]["rates"])
        if ix
        else None
    )
    stores = None
    if mode == "full":
        wr = compressor.Compressor(d.ratio, d.past, d.graph_batch)
        meta = compressor.geometry(wr)
        stores = compressor.traffic(wr, meta)
    return w, g, stores


def bw(r, level, n):
    return min(r[level + "_one"] * n, r[level + "_peak"])


def core_terms(w, r, sm):
    m = w["graph_batch"]
    tiles = w["tiles"]
    # One CTA per row. Padding still issues tile work, but does not fetch
    # additional KV records. Concurrent requests share each pool's bandwidth.
    active = min(sm, m)
    l2 = (w["kv_requested_sector_bytes"] + w["q_read_bytes"] + w["output_write_bytes"]) / bw(r, "l2", active)
    refill = (w["kv_unique_sector_bytes"] + w["q_read_bytes"]) / bw(r, "hbm", active)
    return (
        ceil(m / sm),
        max(max(tiles), ceil(sum(tiles) / sm)) - 1,
        int(bool(w["index_mapping_bytes"])),
        w["max_compressed_tile_page_visits"],
        refill,
    ), l2


def index_services(g, mode, p, sm):
    r, a = p["rates"], p["index"]
    launch = p["graph"]["launch"]
    b, n = g["batch"], max(g["compressed_visible"])
    split = max(1, g["active_scan_ctas"])
    # The logits grid is persistent. Scan and cooperative selection are
    # distinct kernels; a short row takes the direct copy path.
    scan = max(
        g["index_scan_requested_bytes"] / bw(r, "l2", split),
        g["tensor_flops"] * sm / (split * r["bf16"]),
        a["scan"] * g["scan_waves"],
    )
    work = {"clear": launch + b * indexer.TOPK * 4 / bw(r, "l2", b), "scan": launch + scan}
    if g["candidate_capacity"]:
        size = g["candidate_workspace_bytes"] + g["logits_workspace_bytes"]
        if mode == "full":
            work["publish_candidates"] = 4 * launch + a["publish"] + size / bw(r, "l2", b)
        else:
            work["mask_candidates"] = 2 * (launch + p["aux"]["vector"]) + size / bw(r, "l2", b)
    selected = max(0, n - indexer.TOPK)
    work["topk"] = launch + max(
        a["select"] if selected else 0, selected * b * 4 / bw(r, "l2", min(sm, b * g["topk_cluster"]))
    )
    return work


def split_grid(m, ratio):
    """Native BF16 split-K CTA counts, checked against the independent launch traces."""
    index_ctas = 16 if m in (2, 4, 8) else 20 if m == 24 else 5
    return index_ctas, 64 if m == 24 else 48 * ratio


def services(parsed, work, p, inventory):
    d, mode, ix = parsed
    w, g, stores = work
    sm = inventory["sm_count"]
    r, c = p["rates"], p["core"]
    launch, join = p["graph"]["launch"], p["graph"]["join"]
    m = d.graph_batch
    stages = {}
    # Weight reuse is bounded by L2 capacity. Only excess bytes require
    # refills in this optimistic steady-state working-set approximation.
    weights = {
        k: kdim * n * groups * 33 / 32 for k, (kdim, n, groups, _) in MX.items() if k != "index_q" or ix
    }
    if ix:
        weights["input_index_weight"] = 2 * 5120 * 32
    if stores:
        weights["compressor_projection"] = 2 * 5120 * 1024 * d.ratio
        weights["wk"] = stores["wk_weight_reads"]
    miss = max(0, 1 - inventory["l2_bytes"] / sum(weights.values()))

    def gemm(key, k, n, groups, extra, cta, block, rate):
        issued = ceil(m / block) * block
        active = min(sm, cta)
        width = 33 / 32 if rate == "mxfp8" else 2
        traffic = weights[key] + groups * m * (k * width + 2 * n)
        compute = 2 * issued * k * n * groups / r[rate] * sm / active
        memory = max(traffic / bw(r, "l2", active), weights[key] * miss / bw(r, "hbm", active))
        overhead = p["projection"]["split_k"] if rate == "bf16" and extra else 0.0
        stages[key] = (1 + extra) * launch + overhead + max(compute, memory)

    for key, (k, n, count, extra) in MX.items():
        if key in weights:
            gemm(key, k, n, count, extra, ceil(n / 128) * count, 128, "mxfp8")
    if ix:
        # BF16 split-K projections issue a separate reduction.
        index_ctas, compressor_ctas = split_grid(m, d.ratio)
        gemm("input_index_weight", 5120, 32, 1, 1, index_ctas, 32, "bf16")
    if stores:
        gemm("compressor_projection", 5120, 1024 * d.ratio, 1, 1, compressor_ctas, 32, "bf16")
        gemm("wk", 512, 128, 1, 0, 16, 32, "bf16")

    def vector(key, size, ops, ctas):
        active = min(sm, ctas)
        stages[key] = launch + max(
            p["aux"]["vector"], size / bw(r, "l2", active), ops * sm / (active * r["scalar"])
        )

    vector("norm", m * (1792 * 2 + 1280 * 33 / 32 + 1024), m * 1792 * 4, 128 * 2)
    vector("swa", m * (64 * 512 * 3 + 2 * 512 + 528), m * 64 * 512 * 4, ceil(m / 8))
    if stores:
        for key, fields in (
            ("save", ("projected_reads", "state_reads", "state_writes", "latent_writes")),
            ("main_store", ("latent_writes", "main_payload_writes")),
            ("index_store", ("wk_output_writes", "index_payload_writes")),
        ):
            size = sum(stores[k] for k in fields)
            vector(key, size, 2 * size, m)
    if g:
        stages["indexer"] = sum(index_services(g, mode, p, sm).values())
        stages["index_to_core"] = launch
    terms, l2 = core_terms(w, r, sm)
    waves, tail, compressed, pages, refill = terms
    pipeline = max(c["tile"] * tail, l2)
    stages["core"] = (
        launch
        + waves * (c["first"] + compressed * c["extra"])
        + pipeline
        + c["page"] * pages
        + refill * c["exposure"]
    )
    if compressed:
        stages["core"] += launch + w["index_mapping_bytes"] / bw(r, "l2", m)
    if ix:
        stages["input_join"] = join
    if stores:
        stages["query_join"] = stages["publication_join"] = join
    return stages


def estimate(parsed, work, p, inventory, *, trace=False, serial=False):
    d, mode, _ = parsed
    t = services(parsed, work, p["parameters"], inventory)
    nodes, s = layer.schedule(t, mode, {}, serial=serial)
    result = {
        "status": "estimated",
        "family": "deepseek_v41",
        "phase": "decode",
        "boundary": "module",
        "route": layer.route(d, mode),
        "latency_us": s.makespan_us,
        "batch": len(d.past),
        "graph_batch": d.graph_batch,
        "service_us": {n.id: t.get(n.id, 0.0) for n in nodes},
        "index_source": d.index_source,
        "geometry": work[0],
        "profile_id": p["id"],
        "scope": "isolated_vllm_full_cuda_graph_attention_layer",
        "diagnostic_scope": "experimental_direction_and_bottleneck",
    }
    if trace:
        result["trace"] = [
            dict(stage=n.id, stream=n.demand.resource, deps=n.deps, **asdict(s.intervals[n.id]))
            for n in nodes
        ]
    return result


def predict(spec, hw, *, trace=False, profile=None):
    try:
        p = load(hw) if profile is None else profile
        parsed = layer.parse(spec, p["graph_batches"])
        inventory = hw["inventory"]
        return estimate(parsed, geometry(parsed, p, inventory), p, inventory, trace=trace)
    except (KeyError, IndexError, ValueError, TypeError, FileNotFoundError) as err:
        return {"status": "unsupported", "reason": str(err)}


def scenario(spec, hw, src, dst, policy, trace=False, *, profile=None):
    """Re-run on a fixed schedule. Unknown clock and L2 use scalar per SM as proxy."""
    from copy import deepcopy

    if policy not in ("preserve_efficiency", "cap_sustained_rate"):
        raise ValueError("unknown transfer policy")
    p = deepcopy(load(hw) if profile is None else profile)
    q = p["parameters"]
    rates = q["rates"]
    sms = dst["sm"] / src["sm"]
    scalar = dst["scalar_flops_s"] / src["scalar_flops_s"]
    tensor = dst["dense_bf16_flops_s"] / src["dense_bf16_flops_s"]
    dram = dst["dram_bytes_s"] / src["dram_bytes_s"]
    # A narrower interface can reduce even single-CTA service (efficiency
    # policy), or only the aggregate cap (sustained-rate policy).
    if policy == "preserve_efficiency":
        rates["hbm_one"] *= dram
    rates["hbm_peak"] *= dram
    rates["l2_one"] *= scalar / sms
    rates["l2_peak"] *= scalar
    rates["scalar"] *= scalar
    for k in ("bf16", "mxfp8"):
        rates[k] *= tensor
    q["core"]["tile"] *= sms / tensor
    for group, key in (
        ("core", "first"),
        ("aux", "vector"),
        ("projection", "split_k"),
        ("index", "select"),
        ("index", "publish"),
    ):
        q[group][key] *= sms / scalar
    q["index"]["scan"] *= sms / tensor
    inv = dict(hw["inventory"], sm_count=dst["sm"], l2_bytes=dst["l2_bytes"])
    parsed = layer.parse(spec, p["graph_batches"])
    return estimate(parsed, geometry(parsed, p, inv), p, inv, trace=trace)
