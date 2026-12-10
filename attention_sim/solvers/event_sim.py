"""Event model for fixed BF16 core kernels. All durations are microseconds."""

from collections import Counter
from math import ceil
from attention_sim.ir.lowering import lower
from attention_sim.paths.sm100.fixed import requires_paged_simt
from attention_sim.microarch.pipeline import pipeline
from attention_sim.microarch.service_curve import curve


def flow(setup, pipe, online, steps, trace, exposed=0.0):
    # Two score buffers. QK and PV share one measured MMA/copy/handoff
    # pipeline. Each serves equal issued FLOPs for these d_qk=d_v templates.
    # Place QK(k+1) in the gap before PV(k) when its slot is free.
    tensor = soft = output = setup
    releases = [setup, setup]
    ready = []
    events = []

    def emit(label, j, start, end):
        if trace:
            events.append(dict(op=label, k_tile=j, start_us=start, end_us=end))

    def qk(j):
        nonlocal tensor, soft
        t = max(tensor, releases[j % 2])
        tensor = t + pipe / 2
        emit("load_QK_handoff", j, t, tensor)
        t = max(soft, tensor)
        soft = t + online
        emit("online_update", j, t, soft)
        ready.append(soft)

    if steps:
        qk(0)
    for j in range(steps):
        if j + 1 < steps:
            qk(j + 1)
        # Measured recurring statistics/handoff dependency left exposed on the
        # same ring after subtracting its shared control. The generic scalar
        # service already issued above can overlap it.
        earliest = setup + (j + 1) * (pipe + exposed) - pipe / 2
        t = max(tensor, ready[j], output, earliest)
        if earliest > max(tensor, ready[j], output):
            emit("statistics_release_wait", j, max(tensor, ready[j], output), earliest)
        output = tensor = t + pipe / 2
        releases[j % 2] = output
        emit("PV_accumulate", j, t, output)
    return output, events


def paged_prediction(p, profile, trace):
    # The SIMT fallback uses one program per (row, q head, split).
    steps = []
    reqbytes = meta = 0
    for r in p.requests:
        for row in range(r.query):
            lo, hi = p.visible(r, row)
            for _ in range(p.heads):
                for s in range(p.splits):
                    a = lo + (hi - lo) * s // p.splits
                    b = lo + (hi - lo) * (s + 1) // p.splits
                    steps.append(ceil((b - a) / 16))
                    reqbytes += (b - a) * 2 * (p.dim + p.value_dim)
                    if b > a:
                        meta += 4 * (b - a)

    def service(probe, c, n):
        def at(points):
            axis = sorted(map(int, points))
            if n <= axis[-1] or len(axis) == 1:
                return curve(points, n)
            slope = (points[str(axis[-1])] - points[str(axis[-2])]) / (
                axis[-1] - axis[-2]
            )
            return points[str(axis[-1])] + max(0.0, slope) * (n - axis[-1])

        return curve(
            {blocks: at(tab) for blocks, tab in profile["paged"][probe].items()}, c
        )

    t = 0
    events = []
    for base in range(0, len(steps), profile["sm"]):
        wave = steps[base : base + profile["sm"]]
        n = max(wave)
        # Probes include dispatch. Subtract their shared zero-step baseline
        # once using the intercept extrapolated from the shortest two probes.
        score = service("score", len(wave), max(n, 2))
        value = service("normalize_value", len(wave), max(n, 2))
        start = 2 * service("score", len(wave), 2) - service("score", len(wave), 4)
        duration = score + value - max(0, min(start, score, value))
        if trace:
            events.append(
                dict(
                    op="paged_score_update",
                    start_us=t,
                    end_us=t + duration,
                    ctas=len(wave),
                )
            )
        t += duration
    rows = len(steps) // p.splits
    merge = sum(
        service("merge", min(profile["sm"], rows - i), p.splits)
        for i in range(0, rows, profile["sm"])
    )
    if trace:
        events.append(dict(op="merge_output", start_us=t, end_us=t + merge))
    return (
        t + merge,
        events,
        dict(
            ctas=len(steps),
            kv_requested_bytes=reqbytes,
            page_table_request_bytes=meta,
            issued_flops=sum(steps) * 16 * 2 * (p.dim + p.value_dim),
            issued_tensor_flops=0,
            issued_simt_tile_positions=sum(steps) * 16,
            partial_workspace_bytes=rows * p.splits * (p.value_dim + 2) * 4,
        ),
    )


def predict(p, profile, trace=False, service_scale=None, *, solver="event"):
    ring_flow = flow
    if solver == "fast":
        from attention_sim.solvers.fast import flow as ring_flow
        if trace:
            raise ValueError("timeline events require the event solver")
    elif solver != "event":
        raise ValueError("unknown fixed-schedule solver")
    scale = service_scale or {}
    tiles, acc = lower(p)
    result = dict(
        status="estimated",
        profile_id=profile["id"],
        device="b200",
        boundary="core",
        cache=p.cache,
        accounting=acc,
    )
    if p.cache == "cold" and requires_paged_simt(p):
        return dict(
            result,
            status="unsupported",
            reason="SIMT paged service measured on warm replay",
        )
    if requires_paged_simt(p):
        acc["partial_workspace_bytes"] = (
            sum(r.query for r in p.requests)
            * p.heads
            * p.splits
            * (p.value_dim + 2)
            * 4
        )
    if (
        acc["allocated_kv_bytes"]
        + acc["query_bytes"]
        + acc["output_bytes"]
        + acc["partial_workspace_bytes"]
        > profile["global_bytes"]
    ):
        return dict(result, status="invalid", reason="state exceeds device capacity")
    if requires_paged_simt(p):
        if p.dim != 128 or p.value_dim != 128 or p.splits not in (1, 2, 4):
            return dict(
                result,
                status="unsupported",
                reason="paged timing calibrated for D=128 and split=1/2/4",
            )
        t, events, physical = paged_prediction(p, profile, trace)
        acc.update(physical)
        result.update(
            route="simt_paged",
            latency_us=t,
            trace=events,
            dominant="paged_score_and_value_composite",
        )
        return result
    scope = profile["routes"][p.route]
    # Individual CUTLASS scheduler maps blockIdx.x to Q tile (fastest).
    order = {r.name: i for i, r in enumerate(p.requests)}
    tiles.sort(key=lambda t: (order[t.request], t.head, t.q0))
    acc["issued_tensor_flops"] = acc["issued_flops"]
    events = []
    total = 0.0
    setup_sum = pipe_sum = soft_sum = memory_sum = 0.0
    fill = 0
    # Steady-state ring replay. Capacity bound reports input reads only.
    resident = Counter()
    streaming = (
        acc["visible_unique_kv_bytes"] + acc["query_bytes"] + acc["output_bytes"]
        > profile["l2"]
    )
    for first in range(0, len(tiles), profile["sm"]):
        wave = tiles[first : first + profile["sm"]]
        longest = max(wave, key=lambda op: (op.nsteps, op.qrows))
        n = longest.nsteps
        setup, step, soft, exposed = pipeline(
            scope, len(wave), p.heads // p.kv_heads, longest.qrows, n
        )
        setup *= scale.get("setup", 1.0)
        step *= scale.get("copy_mma_handoff", 1.0)
        soft *= scale.get("online_softmax", 1.0)
        exposed *= scale.get("online_softmax", 1.0)
        span, ev = ring_flow(setup, step, soft, n, trace, exposed)
        bytes_by_panel = Counter()
        for t in wave:
            key = (t.request, t.kv_head)
            bytes_by_panel[key] = max(
                bytes_by_panel[key], (t.stop - t.start) * 2 * (p.dim + p.value_dim)
            )
        wave_fill = sum(bytes_by_panel.values()) if streaming else 0
        if p.cache == "cold" and not streaming:
            wave_fill = sum(
                max(0, extent - resident[key]) for key, extent in bytes_by_panel.items()
            )
            for key, extent in bytes_by_panel.items():
                resident[key] = max(resident[key], extent)
        fill += wave_fill
        bound = wave_fill / curve(profile["hbm"], len(wave))
        # Independent sustained KV packet service, changing only the cache tier.
        # Charge compulsory cold fills once per unique panel in this invocation.
        if p.cache == "cold" and wave_fill:
            size = scope["tile_k"] * p.dim * 2
            tier = profile["kv_service"][str(size)]
            diff = curve(
                {k: max(0.0, v["stream_us"] - v["hot_us"]) for k, v in tier.items()},
                len(wave),
            )
            bound = max(bound, span - setup + diff * wave_fill / (size * len(wave)))
        bound *= scale.get("memory_tier", 1.0)
        if trace:
            events.append(
                dict(op="wave_setup", wave=first, start_us=total, end_us=total + setup)
            )
            for e in ev:
                events.append(
                    dict(
                        e,
                        wave=first,
                        start_us=total + e["start_us"],
                        end_us=total + e["end_us"],
                    )
                )
            if bound > span - setup:
                events.append(
                    dict(
                        op="HBM_exposed",
                        wave=first,
                        start_us=total + span,
                        end_us=total + setup + bound,
                    )
                )
        total += setup + max(span - setup, bound)
        setup_sum += setup
        pipe_sum += step * n
        soft_sum += max(soft, exposed) * n
        memory_sum += bound
    costs = dict(
        setup=setup_sum,
        copy_mma_handoff=pipe_sum,
        online_softmax=soft_sum,
        hbm_floor=memory_sum,
    )
    acc["estimated_hbm_input_fill_bytes"] = fill
    active = min(profile["sm"], len(tiles))
    rates = profile["tensor"]
    flops = (
        curve(dict(zip(rates["widths"], rates["flops_per_us"])), scope["tile_k"])
        * active
        / profile["sm"]
    )
    result["independent_service_estimates_us"] = dict(
        bf16_tensor=acc["issued_flops"] / flops,
        l2_input=acc["kv_requested_bytes"] / curve(profile["l2_bw"], active),
        hbm_input=memory_sum
        if p.cache != "cold"
        else fill / curve(profile["hbm"], active),
    )
    result["cache_evidence"] = (
        "capacity scenario; HBM fills are inferred, not counter readings"
    )
    return dict(
        result,
        route="cutlass_" + p.route,
        latency_us=total,
        service_us=costs,
        dominant=max(costs, key=costs.get),
        trace=events,
        trace_scope="longest CTA in each admission wave; overlapping resource services",
    )
