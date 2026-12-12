"""Resource model for prepared head64 DeepSeek V4.0 FlashMLA decode."""

from dataclasses import asdict, dataclass
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.deepseek_v4.prepared_decode import shape as decode_shape
from attention_sim.solvers.resource import solve

PROFILE = "v4_decode_resource.json"
BACKEND = "FLASHMLA_SPARSE_DSV4"
HEADS, DIM, WINDOW, TILE = 64, 512, 128, 64
RECORD, WINDOW_PAGE, COMPRESSED_PAGE = 584, 37440, 1728
WORKER_STRIDES = {"swa": (37440, None), "hca": (47808, 47808)}
Q_BYTES = HEADS * DIM * 2
OUT_BYTES = Q_BYTES + HEADS * 4
PARTIAL_BYTES = HEADS * (DIM + 1) * 4
TILE_FLOPS = 4 * HEADS * DIM * TILE


@dataclass(frozen=True)
class Decode:
    variant: str
    past: tuple[int, ...]
    cache: str = "hot"


@dataclass(frozen=True)
class Work:
    dispatch: str
    widths: tuple[int, int]
    window: tuple[int, ...]
    compressed: tuple[int, ...]
    window_pages: int
    compressed_pages: int
    splits: tuple[int, ...]
    critical_tiles: int
    issued_tiles: int
    active_main: int
    active_combine: int
    partials: int

    @property
    def route(self):
        return "swa" if not self.widths[1] else f"hca_{self.dispatch}"

    @property
    def batch(self):
        return len(self.window)

    def main_grid(self, sm):
        return (1, self.batch if self.dispatch == "direct" else sm, 1)

    @property
    def combine_grid(self):
        return (self.batch, 1, HEADS // 8) if self.dispatch == "split" else None


def shape(spec):
    fields = dict(spec)
    if fields.pop("phase", "decode") != "decode" or fields.pop("target_spec", "b200") != "b200":
        raise ValueError("requires B200 single-token decode")
    cache = fields.pop("cache", "hot")
    if cache not in ("hot", "cold"):
        raise ValueError("expected hot replay or a cold-cache diagnostic")
    variant, past = decode_shape(fields)
    if len(past) > 128 or max(past) >= 1048576:
        raise ValueError("requires batch 1–128 and visible length ≤1048576")
    return Decode(variant, tuple(past), cache)


def schedule(tiles, extra_width, sm):
    if WINDOW + extra_width <= 640:
        return "direct", (1,) * len(tiles), max(tiles) * ceil(len(tiles) / sm), min(sm, len(tiles))
    budget = ceil(sum(n + 5 for n in tiles) / sm) + 5
    splits = [0] * len(tiles)
    req = offset = active = longest = 0
    while req < len(tiles):
        left, work = budget, 0
        while left > 5 and req < len(tiles):
            count = min(tiles[req] - offset, left - 5)
            splits[req] += 1
            offset += count
            work += count
            left -= count + 5
            if offset == tiles[req]:
                req += 1
                offset = 0
        active += 1
        longest = max(longest, work)
    return "split", tuple(splits), longest, active


def geometry(case, sm, *, probe_width=None):
    visible = tuple(n + 1 for n in case.past)
    raw = tuple(min(n, WINDOW) for n in visible)
    comp = tuple(n // WINDOW if case.variant == "hca" else 0 for n in visible)
    width = probe_width or (max(128, 1 << (max(1, max(comp)) - 1).bit_length()) if case.variant == "hca" else 0)
    tiles = tuple(ceil(r / TILE) + ceil(c / TILE) for r, c in zip(raw, comp, strict=True))
    dispatch, splits, critical, main = schedule(tiles, width, sm)
    raw_pages = sum((n - 1) // TILE - (n - r) // TILE + 1 for n, r in zip(visible, raw, strict=True))
    active_combine = min(sm, 8 * sum(s > 1 for s in splits))
    return Work(dispatch, (WINDOW, width), raw, comp, raw_pages, sum(ceil(c / 2) for c in comp),
                splits, critical, sum(tiles), main, active_combine, sum(s for s in splits if s > 1))


def traffic(work):
    raw, comp = sum(work.window), sum(work.compressed)
    writes = OUT_BYTES * sum(n == 1 for n in work.splits) + work.partials * PARTIAL_BYTES
    reads = Q_BYTES * sum(work.splits) + (RECORD + 4) * (raw + comp)
    return dict(window_payload_bytes=raw * RECORD, compressed_payload_bytes=comp * RECORD,
                touched_window_page_bytes=work.window_pages * WINDOW_PAGE,
                touched_compressed_page_bytes=work.compressed_pages * COMPRESSED_PAGE,
                valid_index_bytes=4 * (raw + comp), query_fragment_read_bytes=Q_BYTES * sum(work.splits),
                main_read_bytes=reads, main_write_bytes=writes, split_partial_bytes=work.partials * PARTIAL_BYTES,
                combine_write_bytes=OUT_BYTES * sum(n > 1 for n in work.splits),
                logical_qk_pv_flops=4 * HEADS * DIM * (raw + comp), issued_bf16_flops=work.issued_tiles * TILE_FLOPS,
                issued_fp8_flops=0, sink_terms=HEADS * work.batch)


def load_decode_profile(hardware, path=None):
    model = read_profile(PROFILE, path)
    if (model.get("kind"), model.get("base_id")) != ("b200_v4_decode_resource", hardware["id"]):
        raise ValueError("invalid B200 V4.0 decode resource profile")
    return model


def memory_terms(work, hardware, cache):
    payload = traffic(work)
    l2 = stream_rate(hardware, "l2", 32768, work.active_main)
    hbm = stream_rate(hardware, "hbm", 32768, work.active_main)
    unique = (Q_BYTES * work.batch + payload["window_payload_bytes"]
              + payload["compressed_payload_bytes"] + payload["valid_index_bytes"])
    footprint = unique + payload["main_write_bytes"] + payload["combine_write_bytes"]
    resident = 0. if cache == "cold" else min(1., hardware["inventory"]["l2_bytes"] / footprint)
    misses = unique * (1 - resident)
    payload.update(replay_footprint_bytes=footprint, hbm_input_bytes=misses)
    main_l2 = (payload["main_read_bytes"] + payload["main_write_bytes"]) / l2
    hbm_extra = misses * max(0., 1 / hbm - 1 / l2)
    combine_l2 = 0.
    if work.partials:
        combine_l2 = (payload["split_partial_bytes"] + payload["combine_write_bytes"]) / stream_rate(
            hardware, "l2", 16384, work.active_combine)
    return payload, main_l2, hbm_extra, 1 - resident, combine_l2


def estimate(case, hardware, profile, *, trace=False, probe_width=None):
    sm = hardware["inventory"]["sm_count"]
    work = geometry(case, sm, probe_width=probe_width)
    payload, l2, hbm, miss_fraction, combine_l2 = memory_terms(work, hardware, case.cache)
    main = profile["main"]
    stages = {
        "pipeline_setup": main[f"{work.dispatch}_setup_us"],
        "dependent_tile_pipeline": (work.critical_tiles - 1) * main["tile_us"],
        "exposed_l2": l2 * main["l2_service_ratio"],
        "hbm_refill": miss_fraction * main["first_miss_us"] + hbm,
    }
    main_us = sum(stages.values())
    nodes = []
    groups = [Workgroup("main", "sparse_attention")]
    prev = ()
    for key, us in stages.items():
        nodes.append(PhysicalOp(key, key, "main", ResourceDemand(key, us, "us"), prev))
        prev = (key,)
    combine_us = overlap = 0.
    if work.dispatch == "split":
        combine = profile["combine"]
        overlap = min(main_us, combine["pdl_overlap_us"] if work.partials else combine["empty_overlap_us"])
        tail = (combine["setup_us"] + (max(work.splits) - 1) * combine["per_split_us"]
                + combine_l2 * combine["l2_service_ratio"] if work.partials else combine["empty_tail_us"])
        groups.append(Workgroup("combine", "split_combine"))
        nodes.extend((
            PhysicalOp("combine_pdl", "combine_pdl", "combine", ResourceDemand("combine_pdl", overlap, "us"),
                       earliest_us=main_us - overlap),
            PhysicalOp("combine_tail", "combine_tail", "combine", ResourceDemand("combine_tail", tail, "us"),
                       (*prev, "combine_pdl")),
        ))
        combine_us = overlap + tail
    plan = KernelPlan("flashmla_dsv4_head64", tuple(Resource(n.id, "us") for n in nodes), tuple(groups), tuple(nodes))
    result = solve(plan)
    return dict(status="estimated", family="deepseek_v4", variant=case.variant, boundary="core", phase="decode",
                backend=BACKEND, route=work.route, dispatch=work.dispatch, cache_assumption=case.cache,
                validation_scope="prepared_cuda_graph_core" if case.cache == "hot" else "isolated_cache_control",
                latency_us=result.makespan_us, service_us=dict(main=main_us, combine=combine_us, pdl_overlap=overlap),
                main_services_us=stages, traffic=payload, geometry=asdict(work),
                layout=dict(window_page_stride=WORKER_STRIDES[case.variant][0],
                            compressed_page_stride=WORKER_STRIDES[case.variant][1],
                            window_entries_per_page=64, compressed_entries_per_page=2 if work.widths[1] else None),
                launch=dict(main=work.main_grid(sm), combine=work.combine_grid),
                profile_id=profile["id"], hardware_profile_id=hardware["id"],
                **({"trace": [dict(stage=n.label, workgroup=n.workgroup, **asdict(result.intervals[n.id]))
                              for n in nodes]} if trace else {}))


def predict(spec, hardware, profile, *, trace=False):
    try:
        case = shape(spec)
        work = geometry(case, hardware["inventory"]["sm_count"])
    except (KeyError, TypeError, ValueError) as error:
        return dict(status="unsupported", reason=str(error))
    if work.route not in profile.get("verified_routes", ()):
        return dict(status="unsupported", reason="V4.0 decode route has no passing validation")
    return estimate(case, hardware, profile, trace=trace)
