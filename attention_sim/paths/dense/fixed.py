"""Phase and memory lowering for the pinned B200 fixed CUTLASS recipes."""

from collections import Counter
from functools import lru_cache

from attention_sim.hardware.resource import phase, service, stream_rate
from attention_sim.ir.lowering import lower
from attention_sim.ir.resource import Claim, KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.memory.cache import RegionCache
from attention_sim.microarch.service_curve import curve
from attention_sim.solvers.resource import solve


def packets(wave, tile_k, cache):
    """Count issued L2 requests and cohort-coalesced HBM fills in tile order."""
    depth = max(tile.nsteps for tile in wave)
    for j in range(depth):
        regions = Counter()
        for tile in wave:
            if j >= tile.nsteps:
                continue
            start = tile.start + j * tile_k
            rows = min(tile_k, tile.stop - start)
            regions[tile.request, tile.kv_head, start, rows] += 1
        for tensor in ("k", "v"):
            l2 = sum(rows * 256 * count for (*_, rows), count in regions.items())
            hbm = sum(cache.read((tensor, *key), key[-1] * 256) for key in regions)
            yield (tensor, j), (l2, hbm)


def _copy_order(route, steps):
    if route == "decode" and steps > 1:
        yield "k", 0
        for j in range(1, steps):
            yield "k", j
            yield "v", j - 1
        yield "v", steps - 1
    else:
        for j in range(steps):
            yield "k", j
            yield "v", j


def sustained(profile, level, packet, ctas):
    """Issue-limited until the measured whole-chip bandwidth cap."""
    points = profile["memory"][level][str(packet)]
    knee, peak = sorted(map(int, points))[-2:]
    return min(points[str(peak)], points[str(knee)] * ctas / knee) if ctas > knee else curve(points, ctas)


def _wave_plan(profile, route, geometry, ctas, steps, traffic, scale, *, first_wave):
    measured = profile["routes"][route]
    transport = measured["transport"]
    tile_bytes = 32768 if route == "prefill" else 16384
    rate = sustained if profile.get("steady") else stream_rate
    compact = profile.get("prefill") if route == "prefill" else None
    if compact:
        def rate(profile, level, tile_bytes, ctas):
            points = profile["memory"][level][str(tile_bytes)]
            return min(points["1"] * ctas, points[str(max(map(int, points)))])
    resources = (
        Resource("cta_slots", "slot", capacity=profile["inventory"]["sm_count"]),
        Resource("kv_buffers", "slot", capacity=measured["kv_credits"]),
        Resource("score_0", "slot"),
        Resource("score_1", "slot"),
        Resource("setup", "us"),
        Resource(transport, "us"),
        Resource("tensor", "us"),
        Resource("online", "us"),
        Resource("tmem", "us"),
        Resource("stats", "us"),
        Resource("first_k_ready", "us"),
        Resource("l2", "byte", rate_per_us=rate(profile, "l2", tile_bytes, ctas)),
        Resource("hbm", "byte", rate_per_us=rate(profile, "hbm", tile_bytes, ctas)),
    )
    group = Workgroup("wave", "identical-residency cohort", (Claim("resident", "cta_slots", ctas),))
    ops = []

    def add(key, label, resource, quantity, *, unit="us", **kwargs):
        ops.append(PhysicalOp(key, label, group.id, ResourceDemand(resource, quantity, unit), **kwargs))
        return key

    if compact:
        def service_at(field):
            return curve({n: row[field] for n,row in compact["steady"].items()}, ctas)
        fill, pipe_step, exposed = map(service_at, ("fill","pipe","online"))
        phases = dict(compact["phases"].items(), barrier=0.)
        phases["qk"] = phases["pv"] = phases["mma"]
        first = compact["first"]
    else:
        pipe, stats, common = (
            service(profile, route, name, geometry, ctas) for name in ("pipe", "stats", "common")
        )
        fill = pipe["setup_us"] + max(0.0, stats["setup_us"] - common["setup_us"])
        pipe_step = pipe["step_us"]
        exposed = max(0., stats["step_us"] - common["step_us"])
        phases = {name: phase(profile, route, name, ctas) for name in measured["phases_us"]}
        ready = profile.get("first_ready_extra_us", {}).get(transport)
        first = curve(ready, ctas) if ready else 0.
    copy_scale = scale.get("copy_mma_handoff", 1)
    online_scale = scale.get("online_softmax", 1)
    memory_scale = scale.get("memory_tier", 1)
    setup = fill * scale.get("setup", 1)
    if not first_wave:
        setup = max(0.0, setup - profile["launch_us"] * scale.get("setup", 1))
    # The detached control bounds the recurrence while the calibrated phases
    # are allowed to take longer under dependencies or memory contention.
    cadence = pipe_step * copy_scale + exposed * online_scale
    steady = profile.get("steady")
    saving = 0.0
    if steady and route == "decode" and geometry == steady["geometry"] and ctas <= steady["max_ctas"]:
        saving = max(0.0, stats["step_us"] - common["step_us"] - steady["online_exposed_us"]) * online_scale
    compute = {name: 2 * max(0.0, phases[name] - phases["barrier"]) * copy_scale for name in ("qk", "pv")}
    issue_cost = phases["copy_issue"] * copy_scale
    previous_issue = add("setup", "setup", "setup", setup)
    first_wait = 0.0
    if first and traffic["k", 0][1]:
        first_wait = first * memory_scale
        add("first_k_ready", "first_k_ready", "first_k_ready", first_wait, deps=("setup",))
    memory_ready = {}
    for tensor, j in _copy_order(route, steps):
        packet = f"{tensor}:{j}"
        issue = add(
            f"issue:{packet}",
            f"{transport}_issue",
            transport,
            issue_cost,
            deps=(previous_issue,),
            acquire=(Claim(packet, "kv_buffers"),),
        )
        previous_issue = issue
        l2, hbm = traffic[tensor, j]
        if hbm:
            issue = add(f"hbm:{packet}", "hbm_fill", "hbm", hbm * memory_scale, unit="byte", deps=(issue,))
        memory_ready[tensor, j] = add(
            f"l2:{packet}",
            "l2_read",
            "l2",
            l2 * memory_scale,
            unit="byte",
            deps=(issue,),
        )

    tensor = "setup"
    for step in range(steps + 1):
        if step < steps:
            j = step
            score = Claim(f"score:{j}", f"score_{j % 2}")
            deps = (tensor, memory_ready["k", j])
            if j == 0 and first and traffic["k", 0][1]:
                deps += ("first_k_ready",)
            tensor = add(
                f"qk:{j}", "qk", "tensor", compute["qk"], deps=deps, acquire=(score,), release=(f"k:{j}",)
            )
            read = add(
                f"tmem:{j}", "tmem_score_read", "tmem", phases["score_read"] * copy_scale, deps=(tensor,)
            )
            add(
                f"online:{j}",
                "online_and_p_publish",
                "online",
                phases["online_to_p"] * online_scale,
                deps=(read,),
            )
        if step:
            j = step - 1
            tensor = add(
                f"pv:{j}",
                "pv",
                "tensor",
                compute["pv"],
                deps=(tensor, f"online:{j}", memory_ready["v", j]),
                release=(f"score:{j}", f"v:{j}"),
                earliest_us=max(
                    0.0,
                    setup
                    + first_wait
                    + step * cadence
                    - saving * max(0, step - (steady["short_steps"] if steady else 0))
                    - compute["pv"],
                ),
            )
    add("final", "row_statistics_and_finalize", "stats", phases["final_stats"] * online_scale, deps=(tensor,))
    return KernelPlan("fixed_sm100_dense_resources", resources, (group,), tuple(ops))


def predict_dense(problem, profile, *, trace=False, service_scale=None, solver="reference"):
    tiles, accounting = lower(problem)
    inventory = profile["inventory"]
    result = dict(
        profile_id=profile["id"], device="b200", boundary="core", cache=problem.cache, accounting=accounting
    )
    if profile.get("steady"):
        result["steady_profile_id"] = profile["steady"]["id"]
    if (
        sum(
            accounting[key]
            for key in (
                "allocated_kv_bytes",
                "query_bytes",
                "output_bytes",
                "partial_workspace_bytes",
            )
        )
        > inventory["global_bytes"]
    ):
        return dict(result, status="invalid", reason="state exceeds device capacity")
    order = {request.name: i for i, request in enumerate(problem.requests)}
    tiles.sort(key=lambda tile: (order[tile.request], tile.head, tile.q0))
    # Both pinned kernels have one CTA per resident SM. Groups of similar
    # lifetime are represented by the longest CTA until per-CTA timing exists.
    wave_size = inventory["sm_count"]
    waves = [tiles[i : i + wave_size] for i in range(0, len(tiles), wave_size)]
    tile_k = 128 if problem.route == "prefill" else 64
    cache = RegionCache(inventory["l2_bytes"])
    if problem.cache == "warm":
        for wave in waves:
            for _ in packets(wave, tile_k, cache):
                pass

    total = 0.0
    l2 = hbm = 0
    spans = Counter()
    trace_rows = []
    scale = service_scale or {}
    skipped = 0
    offset = 0.0
    previous_release = None

    @lru_cache(maxsize=8)
    def exact_wave(geometry, ctas, nsteps, packet_items, first_wave):
        # Profile, recipe and all scale values are fixed within this call.
        # The key contains traffic after real cache-state transitions.
        plan = _wave_plan(
            profile, problem.route, geometry, ctas, nsteps, dict(packet_items), scale, first_wave=first_wave
        )
        return plan, solve(plan)

    for i, wave in enumerate(waves):
        longest = max(wave, key=lambda tile: (tile.nsteps, tile.qrows))
        geometry = longest.qrows if problem.route == "prefill" else problem.heads // problem.kv_heads
        packet = dict(packets(wave, tile_k, cache))
        for l2_bytes, hbm_bytes in packet.values():
            l2 += l2_bytes
            hbm += hbm_bytes
        # A homogeneous decode interior has a repeating pipeline. Keep
        # both endpoints and extrapolate only identical full packets.
        if (
            solver == "approx_fast"
            and not trace
            and problem.route == "decode"
            and longest.nsteps > 128
            and len(set(list(packet.values())[:-2])) == 1
        ):

            def sample(n):
                short = tuple((k, v) for k, v in packet.items() if k[1] < n - 1 or k[1] == longest.nsteps - 1)
                short = tuple(((t, min(j, n - 1)), v) for (t, j), v in short)
                plan, execution = exact_wave(geometry, len(wave), n, short, i == 0)
                service = Counter()
                for op in plan.ops:
                    it = execution.intervals[op.id]
                    service[op.demand.resource] += it.end_us - it.start_us
                return execution.makespan_us, service

            a, sa = sample(48)
            b, sb = sample(80)
            extra = (longest.nsteps - 80) / 32
            total += b + extra * (b - a)
            for key in sb:
                spans[key] += max(0.0, sb[key] + extra * (sb[key] - sa[key]))
            skipped += longest.nsteps - 80
            continue
        if solver in ("exact_fast", "approx_fast"):
            plan, execution = exact_wave(geometry, len(wave), longest.nsteps, tuple(packet.items()), i == 0)
        else:
            plan = _wave_plan(
                profile, problem.route, geometry, len(wave), longest.nsteps, packet, scale, first_wave=i == 0
            )
            execution = solve(plan)
        offset = total
        if previous_release is not None:
            # Admit the tail when enough shorter CTAs have finished, not
            # when the very last CTA in the preceding cohort exits.
            offset = previous_release[len(wave) - 1]
        if profile.get("steady") and problem.route == "prefill":
            final = execution.intervals["final"]
            previous_release = sorted(
                offset + execution.intervals[f"pv:{t.nsteps - 1}"].end_us + (final.end_us - final.start_us)
                for t in wave
            )
        for op in plan.ops:
            interval = execution.intervals[op.id]
            spans[op.demand.resource] += interval.end_us - interval.start_us
            if trace:
                trace_rows.append(
                    dict(
                        op=op.label,
                        id=op.id,
                        wave=i,
                        resource=op.demand.resource,
                        start_us=offset + interval.start_us,
                        end_us=offset + interval.end_us,
                        bytes=op.demand.quantity if op.demand.unit == "byte" else None,
                        dependency_ids=op.deps,
                        waited_for=interval.waited_for,
                    )
                )
        total = max(total, offset + execution.makespan_us)
    trace_rows.sort(key=lambda entry: (entry["start_us"], entry["end_us"]))
    accounting["issued_tensor_flops"] = accounting["issued_flops"]
    accounting["estimated_hbm_input_fill_bytes"] = hbm
    if solver in ("exact_fast", "approx_fast"):
        info = exact_wave.cache_info()
        result["solver"] = dict(
            mode=solver, solved_waves=info.misses, reused_waves=info.hits, extrapolated_steps=skipped
        )
    return dict(
        result,
        status="estimated",
        route="cutlass_" + problem.route,
        recipe="fixed_sm100_dense_resources",
        latency_us=total,
        traffic=dict(l2_requested_bytes=l2, hbm_fill_bytes=hbm),
        service_us=dict(spans),
        dominant=max(spans, key=spans.get),
        dominant_evidence="longest accumulated modeled service, before overlap",
        trace=trace_rows,
        trace_scope="resident CTA cohorts, region cache and detached measured phases",
    )
