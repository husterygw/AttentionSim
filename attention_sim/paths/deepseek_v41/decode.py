"""Prepared SM100 head-64 MegaAttention decode with V4.1 packed caches."""

from bisect import bisect_left
from dataclasses import dataclass
from math import ceil
from random import Random

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.deepseek_v4 import decode as v4_decode
from attention_sim.problem import integer
from attention_sim.solvers.resource import solve

PROFILE = "v41_decode_resource.json"
BACKEND = "FLASHMLA_MEGA_ATTN_DSV41"
VARIANTS = ("swa", "c1", "c2")
HEADS, DIM, WINDOW, TOPK, TILE = 64, 512, 128, 512, 64
SWA_PAGE, COMPRESSED_LOGICAL_PAGE = 32, 128
RECORD, DATA = (528, 288), (512, 256)
BATCH_LIMIT, VISIBLE_LIMIT = 32, 8192
FLASHMLA_REVISION = "0eee43b12f034b657133cf2afca6a72ebb6efccf"


@dataclass(frozen=True)
class Decode:
    ratio: int
    past: tuple[int, ...]
    selected: tuple[tuple[int, ...], ...]
    swa_pages: tuple[tuple[int, ...], ...]
    compressed_pages: tuple[tuple[int, ...], ...]
    graph_batch: int
    cache: str
    index_source: str


def private_pages(touched, rng, start=0):
    count = sum(len(range(lo, hi)) for lo, hi in touched)
    ids = list(range(start, start + count))
    rng.shuffle(ids)
    rows, offset = [], 0
    for lo, hi in touched:
        end = offset + hi - lo
        rows.append((-1,) * lo + tuple(ids[offset:end]))
        offset = end
    return rows


def shape(spec, graph_batches):
    fields = dict(spec)
    ratio = fields.pop("compress_ratio")
    execution = fields.pop("execution", "prepared")
    if (type(ratio) is not int or ratio not in range(3) or execution not in ("prepared", "vllm_worker")
            or integer(fields.pop("topk", TOPK), "topk") != TOPK
            or fields.pop("swa_cache_dtype", "mxfp8") != "mxfp8"
            or fields.pop("compressed_cache_dtype", "nvfp4") != "nvfp4"
            or fields.pop("page_size", SWA_PAGE) != SWA_PAGE
            or fields.get("family") != "deepseek_v41"):
        raise ValueError("expected V4.1 head-64 MegaAttention with Top-K 512 and MXFP8/NVFP4")
    requests = fields["requests"]
    clean = [{k: v for k, v in r.items() if k not in ("selected_indices", "swa_pages", "compressed_pages")}
             for r in requests]
    d = v4_decode.shape(dict(fields, family="deepseek_v4", variant="swa", requests=clean))
    b = len(d.past)
    if b > BATCH_LIMIT or max(d.past) >= VISIBLE_LIMIT or fields.get("boundary", "core") != "core":
        raise ValueError("expected batch 1–32, one query token and visible length ≤8192")
    m = graph_batches[bisect_left(graph_batches, b)] if execution == "vllm_worker" else b
    cp = COMPRESSED_LOGICAL_PAGE // ratio if ratio else 1
    live = [(max(0, p + 1 - WINDOW)//SWA_PAGE, ceil((p+1)/SWA_PAGE)) for p in d.past]
    candidates = [(p + 1) // ratio if ratio else 0 for p in d.past]
    rng = Random(734947)

    def first_free(field):
        return 1 + max((integer(x, field, -1) for r in requests for x in r.get(field, ())), default=-1)

    given_swa = private_pages(live, rng, first_free("swa_pages"))
    given_comp = private_pages([(0, ceil(n/cp)) for n in candidates], rng, first_free("compressed_pages"))
    selected, explicit = [], 0
    for i, (req, n, (lo, hi)) in enumerate(zip(requests, candidates, live, strict=True)):
        if not ratio and ("selected_indices" in req or "compressed_pages" in req):
            raise ValueError("SWA has no compressed index or page table")
        ids = req.get("selected_indices")
        if ids is None:
            count = min(n, TOPK)
            ids = tuple(range(count)) if count == n else tuple(Random(92771 + 127*n + i).sample(range(n), count))
        else:
            if not isinstance(ids, (tuple, list)) or len(ids) > TOPK:
                raise ValueError("expected at most 512 local compressed IDs")
            ids = tuple(integer(x, "selected index", 0) for x in ids)
            if len(set(ids)) != len(ids) or any(x >= n for x in ids):
                raise ValueError("compressed IDs must be distinct and visible to the query")
            explicit += 1

        def table(field, default, length, required):
            vals = req.get(field, default)
            if not isinstance(vals, (tuple, list)) or len(vals) != length:
                raise ValueError(f"{field} must cover the logical page table with {length} entries")
            vals = tuple(integer(x, field, -1) for x in vals)
            if any(vals[j] < 0 for j in required):
                raise ValueError(f"{field} leaves a referenced logical page unbound")
            return vals

        given_swa[i] = table("swa_pages", given_swa[i], hi, range(lo, hi))
        given_comp[i] = table("compressed_pages", given_comp[i], ceil(n/cp), {x//cp for x in ids})
        selected.append(ids)
    source = "none" if not ratio else "explicit" if explicit == b else "mixed" if explicit else "synthetic_private_random"
    return Decode(ratio, d.past, tuple(selected), tuple(given_swa), tuple(given_comp), m, d.cache, source)


def physical_rows(case):
    cp = COMPRESSED_LOGICAL_PAGE // case.ratio if case.ratio else 1

    def slots(table, positions, block):
        return tuple(table[x // block]*block + x % block for x in positions)

    raw = tuple(slots(t, range(max(0, p+1-WINDOW), p+1), SWA_PAGE)
                for p, t in zip(case.past, case.swa_pages, strict=True))
    extra = tuple(slots(t, ids, cp) for t, ids in zip(case.compressed_pages, case.selected, strict=True))
    return raw, extra


def geometry(case, layout):
    raw, extra = physical_rows(case)
    m = case.graph_batch
    b = len(raw)
    valid_raw, valid_extra = tuple(map(len, raw)), tuple(map(len, extra))
    tiles = [max(1, ceil((WINDOW+x if case.ratio else r)/TILE))
             for r, x in zip(valid_raw, valid_extra, strict=True)]
    tiles += [2 if case.ratio else 1] * (m-b)
    reads, unique, touched_pages, tile_pages = 0, 0, [], 0
    extra_tile_pages, critical_pages, dense_extra_tiles = 0, 0, 0
    for pool, rows, fmt in ((0, raw, "swa"), (1, extra, "compressed")):
        if pool and not case.ratio:
            break
        block, width = layout[fmt]["shape"]
        stride = layout[fmt]["strides"][0]
        data, scale = DATA[pool], width-DATA[pool]
        unique_data, scale_union, pages = set(), set(), set()
        for row in rows:
            visits = 0
            for first in range(0, len(row), TILE):
                tile = row[first:first+TILE]
                tile_page = {slot // block for slot in tile}
                tile_pages += len(tile_page)
                if pool:
                    extra_tile_pages += len(tile_page)
                    visits += len(tile_page)
                    dense_extra_tiles += len(tile_page) == 1 and len(tile) == TILE
                sectors = {(slot//block*stride + block*data + slot%block*scale)//32 for slot in tile}
                reads += len(tile)*data + len(sectors)*32
                scale_union.update(sectors)
                unique_data.update(tile)
                pages.update(tile_page)
            critical_pages = max(critical_pages, visits)
        unique += len(unique_data)*data + len(scale_union)*32
        touched_pages.append(len(pages))
    return dict(batch=b, graph_batch=m, valid_swa=valid_raw, valid_selected=valid_extra, tiles=tuple(tiles),
                issued_slots=sum(tiles)*TILE,
                issued_bf16_flops=4*HEADS*DIM*TILE*sum(tiles), valid_flops=4*HEADS*DIM*(sum(valid_raw)+sum(valid_extra)),
                longest_tiles=max(tiles), window_payload_bytes=sum(valid_raw)*RECORD[0],
                compressed_payload_bytes=sum(valid_extra)*RECORD[1], kv_requested_sector_bytes=reads, kv_unique_sector_bytes=unique,
                touched_pages=touched_pages, tile_page_visits=tile_pages, compressed_tile_page_visits=extra_tile_pages,
                max_compressed_tile_page_visits=critical_pages, dense_compressed_tiles=dense_extra_tiles,
                q_read_bytes=m*HEADS*DIM*2, output_write_bytes=m*HEADS*(DIM+DIM//32),
                index_mapping_bytes=m*TOPK*8 if case.ratio else 0)


def load_profile(hw, path=None):
    p = read_profile(PROFILE, path)
    if (p.get("kind"), p.get("base_id"), p.get("flashmla_revision")) != (
            "b200_v41_mega_decode", hw["id"], FLASHMLA_REVISION):
        raise ValueError("incompatible B200 MegaAttention profile")
    return p


def memory_service(work, hw):
    active = min(hw["inventory"]["sm_count"], work["graph_batch"])
    l2 = stream_rate(hw, "l2", 32768, active)
    hbm = stream_rate(hw, "hbm", 32768, active)
    return {
        "l2_us": (work["kv_requested_sector_bytes"] + work["q_read_bytes"] + work["output_write_bytes"]) / l2,
        "hbm_us": (work["kv_unique_sector_bytes"] + work["q_read_bytes"]) / hbm,
    }


def dense_placement(work, ratio):
    # Per-probe C1 effect of complete tiles that share a compressed page.
    # Page-level scheduling is empirical. GPU L2 set mappings are unspecified.
    m = work["graph_batch"]
    return work["dense_compressed_tiles"] * (m - 1) / (m * 8 * (BATCH_LIMIT - 1)) if ratio == 1 else 0.


def estimate(case, hw, p, *, trace=False):
    layout = p["layouts"][str(case.ratio)]
    w = geometry(case, layout)
    memory = memory_service(w, hw)
    variant = "compressed" if case.ratio else "swa"
    coeff = p["warm"][variant]
    serial = coeff["kv_tile_us"] * (w["longest_tiles"]-1)
    pipeline = max(serial, memory["l2_us"])
    hot_placement = p["c1_dense_tile_us"] * dense_placement(w, case.ratio) if case.cache == "hot" else 0.
    cold = 0.
    if case.cache == "cold":
        service = p["cold"]
        cold = (service[variant] + service["low_cta_us"] / case.graph_batch +
                service["hbm_exposure"] * memory["hbm_us"] +
                service["page_visit_us"] * w["max_compressed_tile_page_visits"])
    components = dict(setup=coeff["setup_us"], pipeline=pipeline, page_placement=hot_placement, refill=cold)
    fused = sum(components.values())
    mapped = p["map_us"][case.cache] if case.ratio else 0.
    ops = (PhysicalOp("map", "map_indices", "map", ResourceDemand("stream", mapped, "us")),
           PhysicalOp("fused", "rope_sparse_attention_output_quant", "fused",
                      ResourceDemand("stream", fused, "us"), ("map",))) if case.ratio else (
           PhysicalOp("fused", "rope_sparse_attention_output_quant", "fused", ResourceDemand("stream", fused, "us")),)
    plan = KernelPlan("v41_mega_decode", (Resource("stream", "us"),),
                      tuple(Workgroup(n.id, n.label) for n in ops), ops)
    result = solve(plan)
    answer = dict(status="estimated", family="deepseek_v41", phase="decode", boundary="core", variant=VARIANTS[case.ratio],
                  compress_ratio=case.ratio, backend=BACKEND, cache_assumption=case.cache, index_source=case.index_source,
                  latency_us=result.makespan_us, service_us=dict(map_indices=mapped, fused_attention=fused),
                  fused_services_us=components, geometry=w, memory_service_us=memory, cache_layout=layout,
                  scope="prepared_native_cuda_graph" if case.cache == "hot" else "prepared_cache_displacement",
                  launch=dict(fused=(case.graph_batch, 1, 1), map=(case.graph_batch, 1, 1) if case.ratio else None),
                  profile_id=p["id"], hardware_profile_id=hw["id"])
    if trace:
        answer["trace"] = [dict(stage=n.label, start_us=result.intervals[n.id].start_us,
                                end_us=result.intervals[n.id].end_us, deps=n.deps) for n in ops]
    return answer


def predict(spec, hw, *, trace=False):
    try:
        p = load_profile(hw)
        case = shape(spec, p["graph_batches"])
    except (KeyError, TypeError, ValueError, AttributeError, FileNotFoundError) as error:
        return dict(status="unsupported", reason=str(error))
    if case.ratio not in p["verified_ratios"]:
        return dict(status="unsupported", reason="native SWA/C1/C2 route has no passing independent validation")
    return estimate(case, hw, p, trace=trace)
