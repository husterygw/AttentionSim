"""B200 six-layer Flash prefill with scheduler rewind and bounded decoder work."""

from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v41.decode import TILE, TOPK, WINDOW
from attention_sim.problem import integer

PROFILE = "v41_replay_resource.json"
ROLES = ("swa", "c2_full", "c2_reuse", "c1_full", "c1_reindex", "c1_reuse")


def requests(spec):
    if (
        spec.get("execution") != "vllm_worker"
        or spec.get("target_spec", "b200") != "b200"
        or set(spec) - {"family", "boundary", "execution", "target_spec", "requests"}
    ):
        raise ValueError("requires the B200 TP1 V4.1 Flash prefill worker")
    rows = spec["requests"]
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 8:
        raise ValueError("expected 1 to 8 prefill requests")
    result = {}
    for r in rows:
        name = r["id"]
        if (
            not isinstance(name, str)
            or not name
            or name in result
            or set(r) - {"id", "query_tokens", "past_tokens", "prefix_hit_tokens"}
        ):
            raise ValueError("expected distinct IDs and local prefix or chunk lengths")
        p = integer(r.get("past_tokens", 0), "past_tokens", 0)
        q = integer(r["query_tokens"], "query_tokens")
        h = integer(r.get("prefix_hit_tokens", 0), "prefix_hit_tokens", 0)
        if h >= q or h % 128 or (p and h):
            raise ValueError("local hits require completed 128-token blocks on fresh admission")
        # A hit no larger than the window is discarded by the scheduler.
        cached = h if h > WINDOW else 0
        start = max(0, cached - WINDOW)
        n = q - start
        if n < 64 or p + q > 16384:
            raise ValueError("outside prefill request bounds")
        result[name] = dict(past=p + start, query=n, start=start, replay=cached - start, end=p + q)
    if sum(r["query"] for r in result.values()) > 8192:
        raise ValueError("requires a single scheduled step of at most 8192 rows")
    return dict(sorted(result.items(), key=lambda pair: pair[1]["query"]))


def layout(rows, cfg, *, control=False):
    n = sum(r["query"] for r in rows.values())
    m = next(s for s in cfg["graphs"] if s >= n)
    split = not control and m >= cfg["threshold"]
    sizes = [min(WINDOW, r["query"]) if split else r["query"] for r in rows.values()]
    k = sum(sizes)
    padded = next(s for s in cfg["subgraphs"] if s >= k) if split else m
    kept = []
    offset = 0
    for r, length in zip(rows.values(), sizes, strict=True):
        offset += r["query"]
        if split:
            kept.extend(range(offset - length, offset))
    return dict(
        padded=m,
        graph=padded if split else None,
        kept=kept if split else None,
        query=[r["query"] for r in rows.values()],
        past=[r["past"] for r in rows.values()],
        start=[r["start"] for r in rows.values()],
        mode="PIECEWISE",
    )


def work(rows, plan):
    split = plan["graph"] is not None
    result = {}
    for role in ROLES:
        inner = split and role.startswith("c1")
        ratio = 2 if role.startswith("c2") else int(role.startswith("c1"))
        writer = role.endswith("full")
        scoring = writer or role.endswith("reindex")
        gather, writes, compressed, outer, selected, tiles, scores, cache = [], 0, 0, 0, 0, 0, 0, 0
        for r in rows.values():
            n = min(WINDOW, r["query"]) if inner else r["query"]
            begin = r["end"] - n
            # The cut layer populated every SWA row before switching batches.
            first = r["start"]
            if inner and not writer and n < r["query"]:
                first = max(first, begin)
            gather.append(n + min(WINDOW - 1, begin - first))
            writes += n
            if ratio:
                stop = r["end"] // ratio
                cache += stop
                protected_end = r["past"] + r["replay"]
                if writer:
                    outer += stop - protected_end // ratio
                    compressed += stop - max(begin, protected_end) // ratio
                if scoring:
                    scores += n * stop
            for pos in range(begin + 1, r["end"] + 1):
                chosen = min(TOPK, pos // ratio) if ratio else 0
                selected += chosen
                tiles += ceil((min(WINDOW, pos - first) + chosen) / TILE)
        # The C2 ring retains just the final eight FP32 KV/score records.
        ring = 4096 * sum(min(8, r["query"]) for r in rows.values()) if role == "c2_full" else 0
        result[role] = dict(
            main_source={0: None, 1: "c1_full", 2: "c2_full"}[ratio],
            index_source=("c1_full" if writer else "c1_reindex")
            if ratio == 1
            else ("c2_full" if ratio else None),
            rows=writes,
            padded=plan["graph"] if inner else plan["padded"],
            gather=gather,
            compressed_rows=cache,
            published=compressed,
            outer_published=outer,
            selected=selected,
            tiles=tiles,
            score_pairs=scores,
            cache_read_bytes=sum(gather) * 528 + cache * 288 + (cache * 132 if scoring else 0),
            ring_write_bytes=ring,
            cache_write_bytes=writes * 528 + compressed * (288 + 132) + ring,
        )
    return result


def services(layers, plan, sms):
    """Physical workload per stage. Shared projections and kernels share rates."""
    for role, job in layers.items():
        if role == "c1_full" and plan["graph"]:
            yield "kv_only", "kv_only", [1, plan["padded"] / 1024]
            yield "gather", "gather", [1, job["rows"] / 1024]
        # MXFP8 projections operate on padded rows. The joined BF16 producer
        # and index branches add work only where the layer owns those paths.
        m = job["padded"] / 1024
        full = int(role.endswith("full"))
        index = int(bool(job["score_pairs"]))
        yield role + ".prep", "prep", [1, m, full, full * m, index, index * m]
        if index:
            # C1 source reduces the packed logits matrix to block scores.
            source = int(role == "c1_full")
            blocks = ceil(job["compressed_rows"] / 8) * job["rows"] if source else 0
            yield (
                role + ".index",
                "index",
                [1, job["rows"] / 1024, job["score_pairs"] / 1e6, source, blocks / 1e6],
            )
        # Each sparse row consumes 64-slot tiles over 64 heads. Gather reads
        # packed rows once per request and writes 1024 B per unpacked KV.
        gather_bytes = sum(job["gather"]) * (528 + 1024) + job["compressed_rows"] * (288 + 1024)
        yield (
            role + ".core",
            "core",
            [1, int(role != "swa"), gather_bytes / 1e6, job["tiles"] / sms, ceil(job["rows"] / sms)],
        )
        yield role + ".output", "output", [1, m]
    if plan["graph"]:
        yield "scatter", "scatter", [1, plan["padded"] / 1024, layers["c1_full"]["rows"] / 1024]


def shared_features(kind, x):
    """Shared launches and per-1024-row costs for the fixed V4.1 worker buffers."""
    if kind == "prep":
        # One extra producer group for a writer and one for a scoring branch.
        one, rows, full, full_rows, index, index_rows = x
        return kind, [one, rows, full + index, full_rows + index_rows]
    if kind == "gather":
        # Seven index_select operations on the seven decoder inputs.
        return "transfer", [7, x[1]]
    if kind == "scatter":
        # Each of the two outputs needs a zero, index_copy and copy.
        # Share one row service for gather/clear. Each live row also
        # moves through index_copy and the final copy.
        return "transfer", [6, x[1] + 2 * x[2]]
    return kind, x


def resource_features(kind, features):
    """One shared projection startup, plus the actual work of each branch."""
    kind,x = shared_features(kind,features)
    if kind == "prep":
        return kind, [*x,0]
    if kind == "output":
        return "prep", [1,x[1],0,0,0]
    if kind == "kv_only":
        return "prep", [1,0,0,0,x[1]]
    if kind == "core":
        # Compressed payload is charged in gather bytes and sparse tiles.
        return kind, [x[0],*x[2:]]
    return kind,x


def estimate(rows, p, hw, *, control=False, trace=False):
    plan = layout(rows, p["schedule"], control=control)
    layers = work(rows, plan)
    cost = {}
    for stage, kind, x in services(layers, plan, hw["inventory"]["sm_count"]):
        kind, x = resource_features(kind, x)
        cost[stage] = sum(a * b for a, b in zip(x, p["rates"][kind], strict=True))
    split = plan["graph"] is not None
    kv_write = 0
    if split:
        kv_write = sum(plan["query"]) * 528 + layers["c1_full"]["outer_published"] * (288 + 132)
    answer = dict(
        status="estimated",
        family="deepseek_v41",
        boundary="swa_replay",
        phase="prefill",
        scope="six_layer_attention_cuda_graph",
        profile_id=p["id"],
        requests=rows,
        recomputed_tokens=sum(r["replay"] for r in rows.values()),
        scheduled_tokens=sum(plan["query"]),
        graph_tokens=plan["padded"],
        decoder_graph_tokens=plan["graph"],
        kv_only_rows=sum(plan["query"]) if split else 0,
        layers=layers,
        service_us=cost,
        latency_us=sum(cost.values()),
        cache_read_bytes=sum(job["cache_read_bytes"] for job in layers.values())
        + sum(4096 for r in rows.values() if r["past"] % 2),
        cache_write_bytes=sum(job["cache_write_bytes"] for job in layers.values()) + kv_write,
    )
    if trace:
        answer["request_order"] = list(rows)
        answer["schedule"] = plan
        # Half-open, request-local compressed record IDs. The cut's second
        # write touches the same suffix and does not extend the logical pool.
        answer["cache_delta"] = {
            name: {
                "swa_rebuild": [r["past"], r["past"] + r["replay"]],
                "c1_append": [r["past"] + r["replay"], r["end"]],
                "c2_append": [(r["past"] + r["replay"]) // 2, r["end"] // 2],
                "c1_rewrite": [max(r["past"] + r["replay"], r["end"] - WINDOW), r["end"]] if split else None,
            }
            for name, r in rows.items()
        }
        timeline = []
        elapsed = 0.0
        for key, us in cost.items():
            timeline.append(dict(stage=key, start_us=elapsed, end_us=elapsed + us))
            elapsed += us
        answer["trace"] = timeline
    if split:
        baseline = estimate(rows, p, hw, control=True)["latency_us"]
        answer.update(untrimmed_us=baseline, saved_us=baseline - answer["latency_us"])
    return answer


def predict(spec, hw, *, trace=False):
    try:
        rows = requests(spec)
        p = read_profile(PROFILE)
        if (p["kind"], p["base_id"]) != ("b200_v41_replay", hw["id"]):
            raise ValueError("incompatible replay profile")
        return estimate(rows, p, hw, trace=trace)
    except (KeyError, TypeError, ValueError, FileNotFoundError, StopIteration) as err:
        return dict(status="unsupported", reason=str(err))
