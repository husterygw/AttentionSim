"""Resources for the B200 default-worker DSA first-prefill indexer boundary."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import ceil, isqrt

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.dsa.indexer import DEFAULTS
from attention_sim.paths.dsa.prefill_indexer import main_route
from attention_sim.problem import integer
from attention_sim.solvers.resource import solve

PROFILE = "dsa_prefill_indexer_resource.json"
GRAPH_MODE = "FULL_AND_PIECEWISE"
PAGE, KEY_BYTES, SPLIT, TOPK = 64, 132, 256, 2048


@dataclass(frozen=True)
class Prefill:
    batch: int
    length: int
    chunks: tuple[int, ...]
    main: str


def shape(spec):
    expected = dict(DEFAULTS, q_heads=128, phase="prefill", target_spec="b200", execution="vllm_worker",
                    graph_mode=GRAPH_MODE)
    if set(spec) - expected.keys() - {"requests", "logits_workspace_mib"} or any(
            spec.get(k, v) != v for k, v in expected.items()):
        raise ValueError("expected B200 default-worker DSA first prefill with private 64-token index pages")
    budget = integer(spec.get("logits_workspace_mib", 512), "logits_workspace_mib")
    requests = spec["requests"]
    if not isinstance(requests, (tuple, list)) or not requests:
        raise ValueError("expected a nonempty batch of requests")
    lengths, ids = set(), set()
    for row in requests:
        if set(row) != {"id", "query_tokens", "past_tokens"} or integer(row["past_tokens"], "past_tokens", 0) != 0:
            raise ValueError("first prefill requires zero history")
        name = row["id"]
        if not isinstance(name, str) or not name or name in ids:
            raise ValueError("request IDs must be unique nonempty strings")
        ids.add(name)
        lengths.add(integer(row["query_tokens"], "query_tokens", 2))
    if len(lengths) != 1:
        raise ValueError("first prefill requires uniform prompt lengths")
    b, n = len(requests), lengths.pop()
    per_chunk = isqrt(budget * 1024**2 // 4) // n
    if b > 128 or b * n > 8192 or per_chunk < 1:
        raise ValueError("requires B≤128, total tokens≤8192, and enough logits space for a whole request")
    main = main_route(n)
    chunks = tuple(min(per_chunk, b - i) for i in range(0, b, per_chunk)) if main != "dense_mha" else ()
    return Prefill(b, n, chunks, main)


def load_prefill_profile(hardware, path=None):
    model = read_profile(PROFILE, path)
    if (model.get("kind"), model.get("base_id")) != ("b200_dsa_prefill_indexer", hardware["id"]):
        raise ValueError("invalid B200 DSA prefill indexer profile")
    return model


@dataclass(frozen=True)
class ChunkWork:
    tokens: int
    valid_pairs: int
    selected_ids: int
    select_scores: int
    tiles: int
    splits: int
    active_scan_ctas: int
    max_splits_per_cta: int
    max_tiles_per_cta: int
    gather_ctas: int
    logits_stride: int
    issued_flops: int
    tma_k_bytes: int


@lru_cache(maxsize=512)
def chunk_work(b, n, sm):
    tokens = b * n
    split_counts = [0] * sm
    clipped_k = 0
    for tile, first in enumerate(range(0, tokens, 2)):
        base = (first // n * n) // 4 * 4
        end = min(tokens, first + 2)
        count = ceil((end - base) / SPLIT)
        split_counts[tile % sm] += count
        clipped_k += min(count * SPLIT, tokens - base)
    q_tiles = ceil(tokens / 2)
    splits = sum(split_counts)
    valid = b * n * (n + 1) // 2
    short = min(n, TOPK)
    selected = b * (short * (short + 1) // 2 + (n - short) * TOPK)
    long_scores = valid - b * short * (short + 1) // 2
    gather_width = min(32, 1 << (max(1, tokens // 16).bit_length() - 1))
    return ChunkWork(tokens, valid, selected, long_scores, q_tiles, splits, min(q_tiles, sm), max(split_counts),
                     ceil(q_tiles / sm), ceil(tokens / gather_width), ceil((tokens + SPLIT) / SPLIT) * SPLIT,
                     2 * splits * SPLIT * 128 * 128, clipped_k * KEY_BYTES)


def traffic(q, hw, measured):
    pressure = max(0., min(1., 4 * q.tokens * q.logits_stride / hw["inventory"]["l2_bytes"] - .4))
    gathered = q.tokens * KEY_BYTES
    logits = q.valid_pairs * 4
    logits_tile = q.splits * 2 * SPLIT * 4
    logits_store = logits_tile * measured["logit_sector_factor"]
    scan_l2 = (q.tma_k_bytes + q.tiles * 128 * (128 + 4)) * measured["scan_read_factor"] + logits_store
    select_read = 4 * q.select_scores * measured["select_read_factor"]
    id_l2 = q.tokens * TOPK * 4 * measured["id_sector_factor"]
    return dict(gathered_index_bytes=gathered, gather_l2_bytes=2 * gathered * measured["gather_sector_factor"],
                scan_l2_bytes=scan_l2, scan_hbm_bytes=pressure * measured["scan_hbm_fraction"] * scan_l2,
                logits_workspace_bytes=q.tokens * q.logits_stride * 4, logits_payload_bytes=logits, logits_tile_bytes=logits_tile,
                topk_l2_bytes=select_read + id_l2, topk_hbm_bytes=pressure * (select_read + id_l2),
                output_index_bytes=q.tokens * TOPK * 4, valid_index_bytes=q.selected_ids * 4)


def terms(q, hardware, model):
    measured = traffic(q, hardware, model["traffic"])
    sm = hardware["inventory"]["sm_count"]
    active = min(sm, q.tokens)
    g_rate = stream_rate(hardware, "l2", 8448, min(sm, q.gather_ctas))
    s_rate = stream_rate(hardware, "l2", 32768, q.active_scan_ctas)
    h_rate = stream_rate(hardware, "hbm", 32768, q.active_scan_ctas)
    t_rate = stream_rate(hardware, "l2", 8192, active)
    th_rate = stream_rate(hardware, "hbm", 8192, active)
    return measured, dict(gather_l2=measured["gather_l2_bytes"] / g_rate,
                          scan_l2=measured["scan_l2_bytes"] / s_rate, scan_hbm=measured["scan_hbm_bytes"] / h_rate,
                          topk_l2=measured["topk_l2_bytes"] / t_rate, topk_hbm=measured["topk_hbm_bytes"] / th_rate)


def predict(spec, hardware, profile, *, trace=False):
    try:
        case = shape(spec)
    except (KeyError, TypeError, ValueError) as error:
        return dict(status="unsupported", reason=str(error))
    groups, ops, all_traffic, quantities = [], [], [], []
    physical_services = ("gather", "scan", "topk")
    resources = tuple(Resource(label, "us") for label in (*physical_services, "l2", "hbm"))
    sm = hardware["inventory"]["sm_count"]
    g, s, t = (profile[key] for key in physical_services)
    deps = ()
    limits = []
    for i, b in enumerate(case.chunks):
        q = chunk_work(b, case.length, sm)
        payload, bandwidth = terms(q, hardware, profile)
        gather = g["launch_us"] + (b - 1) * g["per_request_us"] + bandwidth["gather_l2"] * g["l2_scale"]
        scan = {"tensor_reduce": (q.max_splits_per_cta - 1) * s["split_us"] + (q.max_tiles_per_cta - 1) * s["tile_us"],
                "l2": bandwidth["scan_l2"] * s["l2_exposure"], "hbm": bandwidth["scan_hbm"]}
        topk = {"row_selection": (q.tokens - 1) / sm * t["row_wave_us"] + q.select_scores / 1e6 * t["per_million_scores_us"],
                "l2": bandwidth["topk_l2"] * t["l2_exposure"], "hbm": bandwidth["topk_hbm"]}

        def add(stage, label, resource, duration, predecessors):
            key = f"{i}-{stage}-{label}"
            ops.append(PhysicalOp(key, label, f"{i}-{stage}", ResourceDemand(resource, duration, "us"), predecessors))
            return key

        groups.extend(Workgroup(f"{i}-{stage}", stage) for stage in physical_services)
        kernel = add("gather", "gather_paged_index_k", "gather", gather, deps)
        head = add("scan", "scan_launch", "scan", s["launch_us"], (kernel,))
        scan_nodes = tuple(add("scan", f"scan_{key}", "scan" if key == "tensor_reduce" else key, duration, (head,))
                           for key, duration in scan.items())
        setup = add("topk", "topk_launch", "topk", t["launch_us"], scan_nodes)
        deps = tuple(add("topk", f"topk_{key}", "topk" if key == "row_selection" else key, duration, (setup,))
                     for key, duration in topk.items())
        all_traffic.append(payload)
        quantities.append(q)
        limits.append(dict(scan=max(scan, key=scan.get), topk=max(topk, key=topk.get)))
    result = solve(KernelPlan("dsa_prefill_indexer", resources, tuple(groups), tuple(ops)))
    services = dict.fromkeys(physical_services, 0.)
    for group in groups:
        spans = [result.intervals[op.id] for op in ops if op.workgroup == group.id]
        services[group.kind] += max(s.end_us for s in spans) - min(s.start_us for s in spans)
    total_bytes = {k: sum(v[k] for v in all_traffic) for k in all_traffic[0]} if all_traffic else {}
    total_bytes["peak_logits_workspace_bytes"] = max((v["logits_workspace_bytes"] for v in all_traffic), default=0)
    return dict(status="estimated", family="dsa", boundary="indexer", phase="prefill", execution="vllm_worker",
                route=dict(main=case.main, indexer="gather_logits_topk" if case.chunks else "skipped", graph_mode=GRAPH_MODE),
                latency_us=result.makespan_us, service_us=services, traffic=total_bytes, limits=limits,
                geometry=dict(batch=case.batch, query_per_request=case.length, chunk_requests=list(case.chunks),
                              valid_pairs=sum(q.valid_pairs for q in quantities), issued_tensor_flops=sum(q.issued_flops for q in quantities),
                              chunks=[asdict(q) for q in quantities]), profile_id=profile["id"], hardware_profile_id=hardware["id"],
                **({"trace": [dict(stage=op.label, chunk=op.workgroup, resource=op.demand.resource, **asdict(result.intervals[op.id]))
                              for op in ops]} if trace else {}))
