"""B200 V4-Flash CSA decode from prepared per-request local Top-K IDs."""

from dataclasses import asdict, dataclass
from math import ceil
from random import Random

from attention_sim.hardware.loader import read_profile
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.deepseek_v4 import decode as core
from attention_sim.problem import integer
from attention_sim.solvers.resource import solve

PROFILE = "v4_csa_resource.json"
TOPK, RATIO, PAGE_ENTRIES = 512, 4, 64


@dataclass(frozen=True)
class Case:
    decode: core.Decode
    indices: tuple[tuple[int, ...], ...]
    source: str


def private_selection(past, rank, *, clustered=False):
    committed = (past + 1) // RATIO
    count = min(TOPK, committed)
    if count == committed:
        return tuple(range(count))
    rng = Random(421889 + 17 * past + rank)
    if clustered:
        return tuple(rng.sample(range(count), count))
    return tuple(rng.sample(range(committed), count))


def shape(spec):
    topk = integer(spec.get("topk", TOPK), "topk")
    if topk != TOPK:
        raise ValueError("CSA resource decode requires the V4-Flash Top-K capacity of 512")
    requests = spec["requests"]
    if not isinstance(requests, (list, tuple)):
        raise ValueError("expected a sequence of requests")
    clean = [{k: v for k, v in row.items() if k != "selected_indices"} for row in requests]
    fields = {k: v for k, v in spec.items() if k != "topk"}
    decode = core.shape(dict(fields, requests=clean, variant="swa"))
    indices, supplied = [], 0
    for i, (r, past) in enumerate(zip(requests, decode.past, strict=True)):
        if "selected_indices" not in r:
            indices.append(private_selection(past, i))
            continue
        row = r["selected_indices"]
        if not isinstance(row, (list, tuple)) or len(row) > TOPK:
            raise ValueError("selected_indices must contain at most 512 local IDs")
        ids = tuple(integer(v, "selected_indices", 0) for v in row)
        if len(set(ids)) != len(ids) or any(v >= (past + 1) // RATIO for v in ids):
            raise ValueError("selected_indices must be unique and reference committed entries")
        indices.append(ids)
        supplied += 1
    source = "explicit" if supplied == len(requests) else "mixed" if supplied else "synthetic_private_random"
    return Case(decode, tuple(indices), source)


def work_geometry(case, sm):
    # Use the same SWA recipe and FlashMLA scheduler as SWA/HCA.
    window = core.geometry(case.decode, sm)
    counts = tuple(map(len, case.indices))
    pages = [len({i // PAGE_ENTRIES for i in row}) for row in case.indices]
    tiles = [ceil(r / core.TILE) + ceil(c / core.TILE) for r, c in zip(window.window, counts, strict=True)]
    dispatch, splits, critical, active = core.schedule(tiles, TOPK, sm)
    work = core.Work(dispatch, (core.WINDOW, TOPK), window.window, counts, window.window_pages, sum(pages),
                     splits, critical, sum(tiles), active, 0, 0)
    excess = max(n - ceil(k / PAGE_ENTRIES) for n, k in zip(pages, counts, strict=True))
    return work, tuple(pages), excess


def traffic(case, work, hardware, layout):
    data, l2, hbm, miss_fraction, _ = core.memory_terms(work, hardware, case.decode.cache)
    # An entry's packed data is 576 B plus an 8 B scale stored in the page tail.
    # Page-table lines and scale lines can cover multiple requested IDs.
    map_lines = sum(len({i // (PAGE_ENTRIES * 8) for i in row}) for row in case.indices)
    scale_lines = sum(len({i // 4 for i in row}) for row in case.indices)
    data.update(touched_compressed_page_bytes=work.compressed_pages * layout["compressed_page_bytes"],
                compressed_scale_read_sectors=scale_lines, map_page_table_read_sectors=map_lines,
                map_input_bytes=work.batch * TOPK * 4, map_global_index_bytes=work.batch * TOPK * 4,
                map_row_metadata_bytes=work.batch * (4 + 4 + 1))
    return data, l2, hbm, miss_fraction


def load_csa_profile(hardware, core_profile, path=None):
    p = read_profile(PROFILE, path)
    if (p.get("kind"), p.get("base_id"), p.get("shared_core_id")) != (
            "b200_v4_csa_resource", hardware["id"], core_profile["id"]):
        raise ValueError("invalid B200 CSA resource profile")
    return p


def estimate(case, hardware, core_profile, profile, *, trace=False):
    sm = hardware["inventory"]["sm_count"]
    work, pages, excess = work_geometry(case, sm)
    payload, l2, hbm, missed = traffic(case, work, hardware, profile["layout"])
    main = core_profile["main"]
    main_stages = {
        "pipeline_setup": main["direct_setup_us"],
        "dependent_tile_pipeline": (work.critical_tiles - 1) * main["tile_us"],
        "exposed_l2": l2 * main["l2_service_ratio"],
        "hbm_refill": missed * main["first_miss_us"] + hbm,
    }
    if "locality_us_per_page" in profile:
        main_stages["scattered_page_exposure"] = excess * profile["locality_us_per_page"]
    stages = {"map_indices": profile["map_us"], **main_stages}
    groups = (Workgroup("mapping", "map_indices"), Workgroup("main", "sparse_attention"))
    predecessors = ()
    ops = []
    for stage, duration in stages.items():
        ops.append(PhysicalOp(stage, stage, "mapping" if stage == "map_indices" else "main",
                              ResourceDemand(stage, duration, "us"), predecessors))
        predecessors = (stage,)
    plan = KernelPlan("flashmla_dsv4_csa_head64", tuple(Resource(s, "us") for s in stages), groups, tuple(ops))
    result = solve(plan)
    return dict(status="estimated", family="deepseek_v4", variant="csa", boundary="core", phase="decode",
                backend=core.BACKEND, route="csa_direct", dispatch=work.dispatch, topk=TOPK,
                cache_assumption=case.decode.cache, index_source=case.source,
                validation_scope="prepared_cuda_graph_core" if case.decode.cache == "hot" else "isolated_cache_control",
                latency_us=result.makespan_us, service_us=dict(map_indices=stages["map_indices"], main=sum(main_stages.values())),
                main_services_us=main_stages, traffic=payload, layout=profile["layout"],
                geometry=dict(**asdict(work), committed=tuple((n + 1) // RATIO for n in case.decode.past),
                              selected_pages_per_request=pages),
                launch=dict(map_indices=(work.batch, 1, 1), main=work.main_grid(sm), combine=None),
                profile_id=profile["id"], shared_core_profile_id=core_profile["id"], hardware_profile_id=hardware["id"],
                **({"trace": [dict(stage=op.label, workgroup=op.workgroup, **asdict(result.intervals[op.id]))
                              for op in ops]} if trace else {}))


def predict(spec, hardware, core_profile, profile, *, trace=False):
    try:
        case = shape(spec)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return dict(status="unsupported", reason=str(error))
    if not profile.get("verified"):
        return dict(status="unsupported", reason="CSA needs a passing native holdout")
    return estimate(case, hardware, core_profile, profile, trace=trace)
