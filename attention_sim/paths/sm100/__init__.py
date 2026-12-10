"""CPU timing model for uniform BF16, D=128, paged vLLM attention on B200."""

from math import ceil
from attention_sim.schedules.dense import launch
from attention_sim.hardware.loader import read_profile
from attention_sim.microarch.service_curve import curve
from attention_sim.microarch.pipeline import pipeline


def runtime_profile(path=None):
    return read_profile("vllm_waves.json", path)


def extrapolate(table, x):
    axis = sorted(map(float, table))
    if x <= axis[-1] or len(axis) < 2:
        return curve(table, x)
    a, b = axis[-2:]
    slope = max(0.0, (curve(table, b) - curve(table, a)) / (b - a))
    return curve(table, b) + (x - b) * slope


def probe_time(profile, name, axes):
    table = profile["services"][name]
    if "steps" in axes:
        times = {c: extrapolate(points, axes["steps"]) for c, points in table.items()}
        return extrapolate(times, axes["ctas"])
    if "tokens" in axes:
        # The runtime issues complete 256-token tiles with a predicated tail.
        length = axes["tokens"]
        issued = (
            256 * ceil(length / 256) if length > 256 and name != "kv_read" else length
        )
        by_ctas = {
            c: curve(
                {r: extrapolate(points, issued) for r, points in row.items()},
                axes["rows"],
            )
            for c, row in table.items()
        }
        return extrapolate(by_ctas, axes["ctas"])
    return extrapolate(
        {r: extrapolate(t, axes["splits"]) for r, t in table.items()}, axes["rows"]
    )


def estimate(shape, window, base, profile, sm_budget=None):
    if "services" not in profile:
        raise ValueError("vLLM prediction requires a wave-service profile")
    if base["id"] != profile["base_id"]:
        raise ValueError("wrong hardware profile")
    b, h, g, q, p = shape
    if min(b, h, g, q) < 1 or p < 0 or window < 0 or h % g:
        raise ValueError("invalid dense shape")
    sm = base["sm"]
    budget = sm if sm_budget is None else sm_budget
    if not 1 <= budget <= sm:
        raise ValueError("invalid launch SM budget")
    k = q + p
    span = min(k, window or k)
    phase = "decode" if q == 1 else "prefill"
    scopes = base["routes"][phase]
    group = h // g
    qt, kt, split, ctas, padded = launch(b, h, g, q, k, span, window, budget)
    active = min(sm, ctas)
    clear = curve(profile["clear"], 4 * ceil(max(b * h, sm) / 8) * 8)
    partial_bytes = 0
    reduction = 0.0
    merge_path = "none"
    if split > 1:
        # The installed launcher requires a resident cluster per KV group for DSM.
        capacity = profile["cluster_capacity"].get(str(split), 0)
        cluster = b * g <= capacity and qt <= 32
        merge_path = "cluster" if cluster else "global"
        if not cluster:
            partial_bytes = b * h * split * (128 + 2) * 4
        probes = ("cluster",) if cluster else ("publish", "reduce")
        for name in probes:
            axes = dict(rows=b * h, splits=split)
            reduction += max(
                0.0,
                probe_time(profile, name, axes)
                - probe_time(profile, name, dict(axes, splits=1)),
            )
    wave_overhead = 0.0
    if q == 1:
        start, _, online, _ = pipeline(scopes, active, group, 1, 1)
        length = min(span, ceil(ceil(padded / kt) / split) * kt)
        axes = dict(ctas=ctas, rows=group, tokens=length)

        # A tiled native QK/PV pipe and a QK/statistics pipe share the QK
        # issue and handoff. Use the longer incremental service on this ring.
        def increment(name):
            first = probe_time(profile, name, dict(axes, tokens=1))
            return max(0.0, probe_time(profile, name, axes) - first)

        full_tile = max(increment("decode_wide_pipe"), increment("decode_wide_stats"))
        # CUTLASS issues 128 Q rows. Scale only work above the serial
        # per-iteration handoff. Count memory service independently below.
        serial = max(0, ceil(length / kt) - 1) * online * ctas / active
        execution = serial + min(qt, 128) / 128 * max(0.0, full_tile - serial)
        rate = max(base["tensor"]["flops_per_us"]) * active / sm
        execution = max(execution, b * g * qt * span * 512 / rate)
        short = {
            c: curve(by_row, group) for c, by_row in profile["short_decode_us"].items()
        }
        wave_overhead = max(0.0, extrapolate(short, ctas) - curve(short, active))
        requested = b * g * span * 512
        stage_grid = [split, g, b]
    else:
        start = pipeline(scopes, active, group, min(q, qt), 1)[0]
        fraction = q / (ceil(q / qt) * qt)
        common = curve(profile["common_intercept"][phase], active)
        start = common + fraction * (start - common)
        requested = 0
        work = []
        for offset in range(0, q, qt):
            last = min(q, offset + qt)
            lo = max(0, p + offset + 1 - window) if window else 0
            n = ceil((p + last) / kt) - lo // kt
            _, step, online, _ = pipeline(scopes, active, group, last - offset, n)
            work.append(n * max(step, online) + online)
            requested += b * h * (p + last - lo) * 512
        execution = max(max(work), sum(work) * b * h / active)
        # Isolate the cost of admitting and starting later waves with only
        # one valid key. Their first tile is already in the work integral.
        axes = dict(ctas=ctas, rows=1, tokens=1)
        later = probe_time(profile, "prefill_common", axes) - probe_time(
            profile, "prefill_common", dict(axes, ctas=active)
        )
        _, first, online, _ = pipeline(scopes, active, group, 1, 1)
        wave_overhead = max(
            0.0, later - (ctas / active - 1) * (max(first, online) + online)
        )
        admission = profile["admission"][phase]
        dispatch = max(0.0, extrapolate(admission, ctas) - curve(admission, active))
        wave_overhead = dispatch + fraction * (wave_overhead - dispatch)
        stage_grid = [ceil(q / qt), h, b]
    unique = b * g * min(k, span + q - 1) * 512
    io = b * q * h * 128 * 4
    if unique + io <= base["l2"]:
        mem = (requested + io) / curve(base["l2_bw"], ctas)
        tier = "l2"
    else:
        mem = max(
            (unique + io) / curve(base["hbm"], ctas),
            (requested + io) / curve(base["l2_bw"], ctas),
        )
        tier = "hbm+l2"
    if q == 1:
        axes = dict(ctas=ctas, rows=1, tokens=length)
        read = probe_time(profile, "kv_read", axes) - probe_time(
            profile, "kv_read", dict(axes, tokens=1)
        )
        # Full working set, repeated addresses and predicated page tails are
        # present in the gather probe. Retain a device-wide bandwidth floor.
        bandwidth = (
            max(base["l2_bw"].values()) if tier == "l2" else max(base["hbm"].values())
        )
        mem = max((unique + io) / bandwidth, min(mem, max(0.0, read) + io / bandwidth))
    core = clear + start + max(execution + wave_overhead, mem) + reduction
    writer = curve(
        {gh: extrapolate(tab, b * q) for gh, tab in profile["kv_update"].items()}, g
    )
    return dict(
        route="trtllm_gen_decode" if q == 1 else "trtllm_prefill",
        backend="FLASHINFER",
        core_us=core,
        update_us=writer,
        combined_us=core + writer,
        grid=stage_grid,
        q_tile=qt,
        kv_tile=kt,
        splits=split,
        merge=merge_path,
        partial_state_bytes_upper_bound=partial_bytes,
        kv_requested_bytes=requested,
        kv_unique_bytes=unique,
        memory_tier=tier,
        service_us=dict(
            counter_clear=clear,
            startup=start,
            tile_pipeline=execution,
            wave_admission=wave_overhead,
            data_access=mem,
            reduction=reduction,
        ),
    )


def predict_runtime(problem, base, profile):
    lengths = {(r.query, r.past) for r in problem.requests}
    if (
        len(lengths) != 1
        or problem.cache != "warm"
        or (problem.dim, problem.value_dim) != (128, 128)
        or problem.splits != 1
        or problem.page_size != 64
        or problem.layout != "paged"
        or len({pg for r in problem.requests for pg in r.pages})
        != sum(len(r.pages) for r in problem.requests)
    ):
        return dict(
            status="unsupported",
            reason="requires warm uniform private paged BF16, D=128, 64-token pages and automatic split selection",
        )
    q, p = next(iter(lengths))
    shape = [len(problem.requests), problem.heads, problem.kv_heads, q, p]
    if (q == 1) != (problem.route == "decode"):
        return dict(status="unsupported", reason="vLLM routes by query length")
    if (
        shape[0] * ceil((p + q) / 64) * 64 * problem.kv_heads * 512
        + shape[0] * q * problem.heads * 512
    ) > base["global_bytes"]:
        return dict(status="invalid", reason="B200 capacity exceeded")
    est = estimate(shape, problem.window or 0, base, profile)
    return dict(
        status="estimated",
        latency_us=est["core_us"],
        boundary="core",
        profile_id=profile["id"],
        dominant=max(est["service_us"], key=est["service_us"].get),
        **est,
    )
