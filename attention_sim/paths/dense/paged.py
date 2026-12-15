"""Resource adapter for the pinned BF16 FlashInfer TRTLLM worker decode."""

from dataclasses import asdict, dataclass
from math import ceil

from attention_sim.hardware.loader import digest, page_profile, read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.microarch.service_curve import curve
from attention_sim.solvers.resource import solve

PIPELINE = "paged_pipeline.json"
PAGE = 16
KV_HEADS = 8
Q_HEADS = 32
DIM = 128
KV_TILE = 256
Q_TILE = 8
TOKEN_BYTES = 2*KV_HEADS*DIM*2
PAGE_BYTES = PAGE*TOKEN_BYTES
CACHE_STATES = ("warm", "cold", "after_kv_write")
RECIPE_PREFIX = "fmhaSm100fKernel_QkvBfloat16OBfloat16H128PagedKvCausalP16"


@dataclass(frozen=True)
class Decode:
    boundary: str
    batch: int
    length: int
    pages: tuple
    placement: str
    cache: str


def spec_shape(spec):
    defaults = dict(family="dense", execution="vllm_worker", dtype="bf16", phase="decode", q_heads=32,
                    kv_heads=8, kv_dtype="bf16", head_dim=128, page_size=16, layout="paged", capture_max_length=8192,
                    target_spec="b200", window=0, kv_layout="HND")
    if set(spec) - defaults.keys() - {"requests", "boundary", "cache"} or any(spec.get(k, v) != v for k, v in defaults.items()):
        raise ValueError("expected B200 TRTLLM-gen single-token BF16 HND GQA")
    boundary = spec.get("boundary", "core")
    cache = spec.get("cache", "after_kv_write")
    if boundary not in ("core", "kv_update") or cache not in CACHE_STATES:
        raise ValueError("expected core or kv_update and a supported cache assumption")
    requests = spec["requests"]
    if not requests:
        raise ValueError("at least one request is required")
    explicit = any("pages" in row for row in requests)
    keys = {"id", "query_tokens", "past_tokens"} | ({"pages"} if explicit else set())
    if any(set(row) != keys or row["query_tokens"] != 1 or type(row["query_tokens"]) is not int
           or type(row["past_tokens"]) is not int or not 1 <= row["past_tokens"] <= 8190 for row in requests):
        raise ValueError("expected uniform single-token requests and complete physical page tables when supplied")
    names = [row["id"] for row in requests]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("request IDs must be distinct non-empty strings")
    lengths = {row["past_tokens"] + 1 for row in requests}
    if len(lengths) != 1:
        raise ValueError("the verified worker recipe uses uniform KV lengths")
    length = lengths.pop()
    count = ceil(length/PAGE)
    if explicit:
        if any(len(r["pages"]) != count or any(type(x) is not int or x < 0 for x in r["pages"])
               or len(set(r["pages"])) != count for r in requests):
            raise ValueError("each page table must contain one physical integer ID per page")
        pages = tuple(tuple(r["pages"]) for r in requests)
    else:
        pages = tuple(tuple(range(i*count, (i+1)*count)) for i in range(len(requests)))
    writable = {row[-1] for row in pages}
    if (boundary == "kv_update" or cache == "after_kv_write") and (
            len(writable) != len(requests) or any(writable.intersection(row[:-1]) for row in pages)):
        raise ValueError("a newly appended page must be private to its request")
    return Decode(boundary, len(requests), length, pages, "explicit" if explicit else "disjoint_allocations", cache)


def load_worker_profile(hardware, path=None):
    profile = read_profile("worker_paged_decode.json", path)
    if (profile.get("kind"), profile.get("base_id")) != (
        "b200_worker_paged_bf16_gqa", hardware["id"],
    ):
        raise ValueError("incompatible TRTLLM worker resource profile")
    return compact_profile(profile)


def traffic(case, hardware, measured):
    pages = {p for row in case.pages for p in row}
    unique = len(pages)*PAGE_BYTES
    payload = sum(map(len, case.pages))*PAGE_BYTES
    if case.cache == "after_kv_write":
        retained = len({row[-1] for row in case.pages})*TOKEN_BYTES
    elif case.cache == "warm" and unique <= hardware["inventory"]["l2_bytes"]:
        retained = min(unique, measured["resident_kv_bytes"])
    else:
        retained = 0
    hbm = unique - retained
    return dict(page_table_read_bytes=sum(map(len, case.pages))*4,
                kv_requested_bytes=payload, unique_kv_bytes=unique, assumed_l2_resident_bytes=retained,
                estimated_hbm_kv_read_bytes=hbm, estimated_l2_service_bytes=payload+hbm*measured["l2_miss_requests_per_byte"])


def compact_profile(profile):
    table = read_profile(PIPELINE)
    if table["waves_id"] != profile["waves_id"]:
        raise ValueError("incompatible paged decode pipeline")
    body = {k: v for k, v in profile.items() if k != "id"}
    body["pipeline"] = table["anchors"]
    return dict(body, id=digest(body))


def steady_us(extra_tiles, rates, ratios=None):
    """Online and combined pipeline envelopes overlap. First tile belongs to the shell."""
    if extra_tiles == 0:
        return 0.
    online = extra_tiles * rates["online"]
    pipe = extra_tiles * rates["pipe"] - rates["credit"]
    if ratios is not None:
        online *= ratios["online"]
        pipe *= ratios["tile"]
    return max(online, pipe)


def _plan(case, hw, profile, path, work, *, ratios=None):
    splits = path["grid"][0]
    tiles = ceil(case.length/KV_TILE)
    active = min(hw["inventory"]["sm_count"], KV_HEADS*case.batch*min(splits, tiles))
    l2 = stream_rate(hw, "l2", 16384, active)
    hbm = stream_rate(hw, "hbm", 16384, active)
    tiles_per_cta = ceil(tiles/splits)
    pipe = 0.
    if tiles_per_cta > 1:
        rates = profile["pipeline"].get(str(active))
        if rates is None:
            raise ValueError("unverified active CTA count for paged decode")
        pipe = steady_us(tiles_per_cta - 1, rates, ratios)
    inactive = work["estimated_hbm_kv_read_bytes"] == 0
    tma_ready = hw.get("first_ready_extra_us", {}).get("tma", {})
    startup = profile["shell_us"][path["mode"]]
    first_return = curve(tma_ready, active) if tma_ready and not inactive else 0.
    if case.cache == "after_kv_write" and not inactive:
        prefetch_credit = profile["cache"].get("append_ready_credit_us", 0.)
        startup = max(0., startup-max(0., prefetch_credit-first_return))
        first_return = max(0., first_return-prefetch_credit)
    tail_wait = 0.
    if profile.get("cluster_tail_probe") and path["mode"] == "cluster" and tiles > splits:
        ring = page_profile()
        cell = ring["cells"].get(f"{case.batch*KV_HEADS}/{Q_TILE}/{splits}")
        if ring["id"] != profile["cluster_tail_probe"]:
            raise ValueError("cluster tail probe changed")
        if cell and cell["eligible"]:
            overhang = tiles_per_cta - tiles/splits
            tail_wait = overhang * curve(cell["steady_per_tile"], case.length)
    phases = [Resource("shell", "us"), Resource("l2", "byte", rate_per_us=l2),
              Resource("hbm", "byte", rate_per_us=hbm), Resource("tma_ready", "us"), Resource("tensor_online", "us")]
    group = Workgroup("decode", path["mode"])
    ops = []

    def add(key, stage, resource, amount, deps=(), unit="us"):
        ops.append(PhysicalOp(key, stage, group.id, ResourceDemand(resource, amount, unit), deps=deps))

    add("setup", "launch_and_fused_shell", "shell", startup)
    add("pages", "page_table_read", "l2", work["page_table_read_bytes"], ("setup",), "byte")
    ready_deps = ("pages",)
    if not inactive:
        add("ready", "first_tma_return", "tma_ready", first_return, ("pages",))
        ready_deps = ("ready",)
        add("hbm", "kv_hbm_stream", "hbm", work["estimated_hbm_kv_read_bytes"], ready_deps, "byte")
    add("l2", "kv_l2_stream", "l2", work["estimated_l2_service_bytes"], ready_deps, "byte")
    add("compute", "tensor_online_steady", "tensor_online", max(0., pipe), ready_deps)
    if tail_wait:
        ends = ("l2", "compute") if inactive else ("l2", "compute", "hbm")
        add("tail", "cluster_tail_handoff", "tma_ready", tail_wait, ends)
    return KernelPlan("b200_worker_trtllm_gen_bf16_gqa", tuple(phases), (group,), tuple(ops)), active


def predict(spec, hardware, profile, *, trace=False):
    try:
        case = spec_shape(spec)
    except (KeyError, TypeError, ValueError) as error:
        return dict(status="unsupported", reason=str(error))
    path = profile["dispatch"].get(str(case.batch))
    if path is None:
        return dict(status="unsupported", reason="batch has no matched TRTLLM-gen dispatch evidence")
    update = curve(profile["update_us"], case.batch)
    scope = dict(status="estimated", execution="vllm_worker", boundary=case.boundary, backend="FLASHINFER",
                 recipe="trtllm_gen_bf16_gqa", profile_id=profile["id"], hardware_profile_id=hardware["id"],
                 page_size=PAGE, page_placement=case.placement, cache_assumption=case.cache)
    if case.boundary == "kv_update":
        return dict(scope, latency_us=update, service_us={"kv_write": update},
                    traffic={"kv_write_bytes": case.batch*TOKEN_BYTES})
    work = traffic(case, hardware, profile["cache"])
    plan, active = _plan(case, hardware, profile, path, work)
    execution = solve(plan)
    service = {op.label: execution.intervals[op.id].end_us-execution.intervals[op.id].start_us for op in plan.ops}
    service["visible_split_merge"] = 0.  # This dispatch's merge is inside its main kernel.
    return dict(scope, latency_us=execution.makespan_us, service_us=service, traffic=work,
                logical_tensor_flops=4*case.batch*Q_HEADS*case.length*DIM,
                issued_tensor_flops=4*case.batch*KV_HEADS*Q_TILE*ceil(case.length/KV_TILE)*KV_TILE*DIM,
                kernel=path["kernel"], grid=path["grid"], block=path["block"], cluster_size=path["cluster_size"],
                modeled_active_ctas=active, merge="inside_main" if path["grid"][0] > 1 else "none",
                dominant_service=max(service, key=service.get),
                **({"trace": [dict(stage=op.label, resource=op.demand.resource,
                                   **asdict(execution.intervals[op.id])) for op in plan.ops]} if trace else {}))
