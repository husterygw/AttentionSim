"""B200 V3.2 first-prompt indexer, using the local single-rank prefill dispatch."""

from math import isqrt

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.dsa.indexer import DEFAULTS
from attention_sim.problem import integer


def service(grid, b, n):
    # Interpolate native workers at fixed request length before interpolating batch.
    anchors = sorted(map(int, grid))
    low = max(i for i in anchors if i <= b)
    high = min(i for i in anchors if i >= b)
    times = {}
    for batch in {low, high}:
        points = grid[str(batch)]
        axis = sorted(map(int, points))
        # Extrapolate the last short interval at the total-token capacity boundary.
        if n > axis[-1]:
            x, y = axis[-2:]
            times[batch] = max(
                0,
                points[str(y)] + (n - y) * (points[str(y)] - points[str(x)]) / (y - x),
            )
        else:
            times[batch] = curve(points, n)
    return curve(times, b)


def main_route(n):
    if 1024 < n <= 2048:
        return "dense_mha"
    return "masked_mha" if n == 4096 else "sparse_mqa"


def work(b, n, sm):
    # FULL captures the indexer even on dense MHA. The default worker
    # skips it there. Share the physical work of each executed chunk.
    from attention_sim.paths.dsa.prefill_indexer_resource import chunk_work

    q = chunk_work(b, n, sm)
    return dict(
        gather=(1, b - 1),
        scan=(1, q.max_tiles_per_cta - 1 + q.splits / sm),
        topk=(1, q.tokens / sm, q.select_scores / 1e6),
    )


def stages(profile, b, n, sm):
    return {
        k: sum(x * c for x, c in zip(values, profile["services"][k], strict=True))
        for k, values in work(b, n, sm).items()
    }


def predict(spec, base_path=None, profile_path=None):
    defaults = dict(DEFAULTS, q_heads=128)
    if set(spec) - defaults.keys() - {
        "requests",
        "graph_mode",
        "logits_workspace_mib",
    } or any(spec.get(k, v) != v for k, v in defaults.items()):
        raise ValueError(
            "expected single-rank B200 DSA first prefill with 128 main heads and FP8 index cache"
        )
    mode = spec.get("graph_mode", "eager")
    if mode not in ("eager", "full"):
        raise ValueError("graph_mode must be eager or full")
    budget = integer(spec.get("logits_workspace_mib", 512), "logits_workspace_mib")
    reqs = spec["requests"]
    names = set()
    lengths = set()
    for r in reqs:
        if (
            set(r) != {"id", "query_tokens", "past_tokens"}
            or integer(r["past_tokens"], "past_tokens", 0) != 0
        ):
            raise ValueError("DSA first prefill requires zero history")
        if not isinstance(r["id"], str) or not r["id"] or r["id"] in names:
            raise ValueError("expected unique request IDs")
        names.add(r["id"])
        lengths.add(integer(r["query_tokens"], "query_tokens", 2))
    if len(lengths) != 1:
        raise ValueError("DSA first prefill requires a nonempty uniform batch")
    n = lengths.pop()
    b = len(reqs)
    requests_per_chunk = isqrt(budget * 1024**2 // 4) // n
    if b > 128 or b * n > 8192 or requests_per_chunk < 1:
        return {
            "status": "unsupported",
            "boundary": "indexer",
            "reason": "requires B<=128, total query tokens<=8192, and room for one request's logits",
        }
    base = load(base_path)
    profile=read_profile("dsa_index_stages.json",profile_path)
    if profile["base_id"]!=base["id"] or profile["kind"]!="dsa_index_stages":
        raise ValueError("incompatible prefill indexer profile")
    main = main_route(n)
    skip = mode == "eager" and main == "dense_mha"
    chunks = [] if skip else [min(requests_per_chunk, b - i) for i in range(0, b, requests_per_chunk)]
    k = min(n, 2048)
    parts = [stages(profile, count, n, base["sm"]) for count in chunks]
    times = {stage: sum(x[stage] for x in parts) for stage in profile["services"]}
    total = sum(times.values()) + len(parts) * profile["dispatch_us"][mode]
    return {
        "status": "estimated",
        "family": "dsa",
        "boundary": "indexer",
        "phase": "prefill",
        "route": {
            "main": main,
            "indexer": "skipped" if skip else "gather_logits_topk",
            "graph_mode": mode,
        },
        "latency_us": total,
        "composition_us": total - sum(times.values()),
        "service_us": times,
        "profile_id": profile["id"],
        "geometry": {
            "batch": b,
            "query_per_request": n,
            "visible_pairs": b * n * (n + 1) // 2,
            "selected_pairs": b * (k * (k + 1) // 2 + (n - k) * k),
            "executed_score_pairs": 0 if skip else b * n * (n + 1) // 2,
            "logical_indices_shape": [b * n, 2048],
            "chunk_requests": chunks,
        },
    }
