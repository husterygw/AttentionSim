"""Resource lowering for native BF16 absorbed MLA on B200."""

from dataclasses import asdict, dataclass
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.solvers.resource import solve

PROFILE = "worker_mla_decode.json"
PAGE = 32
HEADS = 128
QK = 576
VALUE = 512
TOKEN_BYTES = QK * 2
PAGE_BYTES = PAGE * TOKEN_BYTES
BATCHES = (1, 2, 4, 8, 16, 32)
STATES = ("warm", "cold", "after_kv_write")


@dataclass(frozen=True)
class Decode:
    batch: int
    length: int
    boundary: str
    cache: str
    placement: str


def spec_shape(spec):
    if spec.get("phase") == "generation":
        spec = dict(spec, phase="decode")
    defaults = dict(family="mla", execution="vllm_worker", phase="decode", dtype="bf16", kv_dtype="bf16",
                    q_heads=HEADS, kv_heads=1, head_dim=QK, page_size=PAGE, layout="paged",
                    capture_max_length=8192, target_spec="b200", window=0)
    if (set(spec) - defaults.keys() - {"requests", "boundary", "cache"}
        or any(spec.get(k, v) != v for k, v in defaults.items())):
        raise ValueError("expected B200 BF16 absorbed MLA decode with 32-token pages")
    boundary = spec.get("boundary", "core")
    cache = spec.get("cache", "after_kv_write")
    if boundary not in ("core", "kv_update") or cache not in STATES:
        raise ValueError("expected the core or KV append and a supported cache state")
    rows = spec["requests"]
    if not rows:
        raise ValueError("expected single-token requests")
    explicit = any("pages" in row for row in rows)
    fields = {"id", "query_tokens", "past_tokens"} | ({"pages"} if explicit else set())
    if any(set(r) != fields or type(r["query_tokens"]) is not int or r["query_tokens"] != 1
           or type(r["past_tokens"]) is not int or r["past_tokens"] < 1 for r in rows):
        raise ValueError("expected single-token requests with uniform positive history")
    ids = [r["id"] for r in rows]
    lengths = {r["past_tokens"] + 1 for r in rows}
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids) or len(lengths) != 1:
        raise ValueError("request IDs must be unique and requests must have uniform history")
    length = lengths.pop()
    if length >= 8192 or len(rows) * length > 8192:
        raise ValueError("outside measured worker token budget")
    if explicit:
        page_count = ceil(length / PAGE)
        if any(len(r["pages"]) != page_count or any(type(p) is not int or p < 0 for p in r["pages"]) for r in rows):
            raise ValueError("expected a complete physical page table for each request")
        if len({p for r in rows for p in r["pages"]}) != page_count * len(rows):
            raise ValueError("the verified worker route uses private pages")
    return Decode(len(rows), length, boundary, cache, "explicit" if explicit else "disjoint_allocations")


def load_worker_profile(hardware, path=None):
    p = read_profile(PROFILE, path)
    if (p["kind"], p["base_id"]) != ("b200_worker_mla_bf16_p32", hardware["id"]):
        raise ValueError("incompatible B200 absorbed MLA worker profile")
    return p


def work(batch, length, card, sm):
    head_groups = HEADS // card["q_tile"]
    peers = card["partners"]
    v_parts = card["v_parts"]
    external = peers == 2
    kv_tile = card["kv_tile"]
    tiles = ceil(length / kv_tile)
    base_x, base_y = (peers, 1) if external else (1, head_groups * v_parts)
    reserved = min(ceil(8192 / (2 * kv_tile)), sm // (base_x * base_y * batch))
    active = min(reserved, tiles)
    serial_tiles = ceil(tiles / reserved)
    # The fixed ring executes full strides after rollover. Empty first-round
    # CTAs skip the MMA, but peers with a partial last stride still issue it.
    issued_tiles = tiles if tiles <= reserved else reserved * serial_tiles
    grid = [base_x * reserved, base_y, batch]
    page_count = ceil(length / PAGE) * batch
    partial_rows = HEADS * batch * active
    partial_o = partial_rows * VALUE * 2 if external else 0
    partial_stats = partial_rows * 8 if external else 0
    qty = dict(logical_tensor_flops=2 * batch * HEADS * length * (QK + VALUE),
               issued_tensor_flops=2 * batch * HEADS * issued_tiles * kv_tile * (QK * v_parts + VALUE),
               issued_tiles_per_request=issued_tiles, valid_tiles_per_request=tiles,
               max_serial_tiles=serial_tiles, reserved_splits=reserved, active_splits=active,
               active_ctas=base_x * base_y * batch * active, grid=grid,
               reducer_grid=[min(8, sm // batch), 2, batch] if external else None,
               page_table_read_bytes=page_count * 4, unique_kv_bytes=page_count * PAGE_BYTES,
               kv_requested_bytes=page_count * PAGE_BYTES * head_groups * v_parts,
               l2_operands_bytes=batch * (issued_tiles * kv_tile * TOKEN_BYTES * head_groups * v_parts
                   + active * HEADS * TOKEN_BYTES * v_parts),
               partial_o_write_bytes=partial_o, partial_stats_write_bytes=partial_stats,
               partial_read_bytes=partial_o + partial_stats,
               partial_workspace_reserved_bytes=batch * HEADS * reserved * (VALUE * 2 + 8) if external else None,
               output_write_bytes=batch * HEADS * VALUE * 2)
    return qty


def memory_terms(qty, first, card, hardware, measured, cache):
    active = qty["active_ctas"]
    initial = first["active_ctas"]
    l2 = stream_rate(hardware, "l2", PAGE_BYTES, active)
    initial_l2 = stream_rate(hardware, "l2", PAGE_BYTES, initial)
    hbm = stream_rate(hardware, "hbm", PAGE_BYTES, active)
    if cache == "warm":
        retained = qty["unique_kv_bytes"]
    elif cache == "after_kv_write":
        retained = qty["grid"][2] * TOKEN_BYTES
    else:
        retained = 0
    dram = qty["unique_kv_bytes"] - retained
    amplification = measured["l2_read_per_operand"]
    write_ratio = measured["main_partial_write_ratio"] if card["partners"] == 2 else 0.
    l2_bytes = qty["l2_operands_bytes"] * amplification + qty["partial_read_bytes"] * write_ratio
    initial_bytes = first["l2_operands_bytes"] * amplification + first["partial_read_bytes"] * write_ratio
    return dict(l2_rate=l2, hbm_rate=hbm, l2_bytes=l2_bytes, hbm_bytes=dram, resident_bytes=retained,
                steady_l2_bytes=max(0., l2_bytes - initial_bytes * l2 / initial_l2))


def merge_features(qty, sm):
    x, y, b = qty["reducer_grid"]
    extra_waves = ceil(x * y * b / sm) - 1
    extra_slices = ceil(8 / x) - 1
    extra_megabytes = (qty["partial_read_bytes"] - b * HEADS * (VALUE * 2 + 8)) / 1e6
    return (1., extra_waves, extra_slices, extra_megabytes)


def build_plan(case, qty, card, hardware, profile):
    sm = hardware["inventory"]["sm_count"]
    first = work(case.batch, 1, card, sm)
    measured = profile["main"][card["mode"]]
    memory = memory_terms(qty, first, card, hardware, measured, case.cache)
    cold = case.cache != "warm"
    base_readiness = measured["cold_ready_us"] if cold else 0.
    first_credit = measured["append_ready_credit_us"] if case.cache == "after_kv_write" else 0.
    # The long-lived internal-reduction CTA overlaps part of its startup wait
    # with the additional steady tiles. It still pays the first-resident-tile shell.
    ready = max(0., base_readiness - first_credit
                - measured["cold_overlap_us"] * (qty["max_serial_tiles"] > 1))
    steady = measured["steady_tile_us"] * (qty["max_serial_tiles"] - 1)
    main_l2 = memory["steady_l2_bytes"] * measured["exposed_l2_fraction"]
    resources = [Resource("shell", "us"), Resource("readiness", "us"), Resource("tensor_online", "us"),
                 Resource("l2", "byte", rate_per_us=memory["l2_rate"]),
                 Resource("hbm", "byte", rate_per_us=memory["hbm_rate"])]
    groups = [Workgroup("core", card["mode"])]
    ops = [PhysicalOp("shell", "first_tile_and_internal_shell", "core", ResourceDemand("shell", measured["warm_shell_us"], "us")),
           PhysicalOp("pages", "page_table_read", "core", ResourceDemand("l2", qty["page_table_read_bytes"], "byte"), ("shell",)),
           PhysicalOp("ready", "first_read_and_admission", "core", ResourceDemand("readiness", ready, "us"), ("pages",)),
           PhysicalOp("hbm", "latent_hbm", "core", ResourceDemand("hbm", memory["hbm_bytes"], "byte"), ("ready",)),
           PhysicalOp("l2", "latent_and_partial_l2", "core", ResourceDemand("l2", main_l2, "byte"), ("ready",)),
           PhysicalOp("tensor", "tensor_online_steady", "core", ResourceDemand("tensor_online", steady, "us"), ("ready",))]
    if qty["reducer_grid"]:
        groups.append(Workgroup("merge", "visible_split_merge"))
        resources.append(Resource("merge", "us"))
        cost = sum(a * b for a, b in zip(profile["merge"]["service"], merge_features(qty, sm), strict=True))
        if case.cache != "after_kv_write":
            cost += profile["merge"]["without_append_us"]
        ops.append(PhysicalOp("merge", "visible_split_merge", "merge", ResourceDemand("merge", cost, "us"), ("hbm", "l2", "tensor")))
    return KernelPlan("worker_mla_absorbed_p32", tuple(resources), tuple(groups), tuple(ops)), memory


def predict(spec, hardware, profile, *, trace=False):
    try:
        case = spec_shape(spec)
    except (KeyError, TypeError, ValueError) as error:
        return dict(status="unsupported", reason=str(error))
    card = profile["dispatch"].get(str(case.batch))
    if card is None:
        return dict(status="unsupported", reason="batch has no verified absorbed MLA launch")
    common = dict(status="estimated", execution="vllm_worker", family="mla", backend="FLASHINFER_MLA",
                  recipe="trtllm_gen_mla_absorbed", boundary=case.boundary, profile_id=profile["id"],
                  hardware_profile_id=hardware["id"], cache_assumption=case.cache, page_placement=case.placement, page_size=PAGE)
    if case.boundary == "kv_update":
        duration = profile["update_us"][str(case.batch)]
        return dict(common, latency_us=duration, service_us={"kv_write": duration},
                    traffic={"kv_write_bytes": case.batch * TOKEN_BYTES})
    qty = work(case.batch, case.length, card, hardware["inventory"]["sm_count"])
    plan, memory = build_plan(case, qty, card, hardware, profile)
    result = solve(plan)
    intervals = result.intervals
    main = max(intervals[s].end_us for s in ("hbm", "l2", "tensor"))
    reducer = intervals.get("merge")
    reduce = reducer.end_us - reducer.start_us if reducer else 0.
    stages = {x.label: intervals[x.id].end_us - intervals[x.id].start_us for x in plan.ops}
    traffic = {k: v for k, v in qty.items() if k.endswith("_bytes")}
    traffic.update(estimated_l2_service_bytes=memory["l2_bytes"], estimated_hbm_kv_read_bytes=memory["hbm_bytes"],
                   assumed_l2_resident_bytes=memory["resident_bytes"])
    if qty["reducer_grid"]:
        traffic["estimated_merge_l2_bytes"] = (qty["partial_read_bytes"] + qty["output_write_bytes"]) * profile["merge"]["l2_ratio"]
    return dict(common, latency_us=result.makespan_us, main_us=main, merge_us=reduce, service_us=stages,
                traffic=traffic, qk_dim=QK, latent_output_dim=VALUE, launch=card,
                geometry={k: v for k, v in qty.items() if k not in traffic},
                merge="separate" if reducer else "inside_main",
                **({"trace": [dict(stage=op.label, resource=op.demand.resource, **asdict(intervals[op.id]))
                              for op in plan.ops]} if trace else {}))
