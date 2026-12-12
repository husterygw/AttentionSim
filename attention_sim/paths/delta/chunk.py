"""SM100 KDA / GDN chunk execution with request-local recurrent state."""

from heapq import heapreplace
from math import ceil, sqrt

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.migration.worker import target_specs
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.delta import recurrent
from attention_sim.paths.sm100.worker_attention import gdn_chunk_parts
from attention_sim.problem import integer
from attention_sim.solvers.resource import solve

STATE = recurrent.STATE
WORKSPACE_TILE = 13824


def parse(spec):
    fields = dict(spec)
    f = fields.pop("family")
    phase = fields.pop("phase", None)
    worker_heads = 96 if f == "kda" else 32
    h = integer(fields.pop("heads", worker_heads), "heads")
    target = fields.pop("target_spec", "b200")
    execution = fields.pop("execution", "prepared")
    requests = fields.pop("requests", None)
    for k, v in dict(
        route="native_prefill", boundary="core", head_dim=128, dtype="bf16", state_dtype="fp32"
    ).items():
        if fields.pop(k, v) != v:
            raise ValueError(f"expected {k}={v}")
    if (
        fields
        or phase not in ("prefill", "chunk")
        or execution not in ("prepared", "vllm_worker")
        or target not in target_specs()
    ):
        raise ValueError("unknown RM20 option or target")
    worker = execution == "vllm_worker"
    if h not in recurrent.RECIPES[f].heads or (worker and h != worker_heads):
        raise ValueError("unsupported local value heads")
    if not isinstance(requests, (list, tuple)) or not 1 <= len(requests) <= (8 if worker else 64):
        raise ValueError("expected 1..8 worker or 1..64 prepared requests")
    past = {}
    lengths = []
    for r in requests:
        if (
            not isinstance(r, dict)
            or set(r) - {"id", "past_tokens", "query_tokens"}
            or not isinstance(r.get("id"), str)
            or not r["id"]
            or r["id"] in past
        ):
            raise ValueError("expected distinct request IDs and token counts")
        p = integer(r.get("past_tokens", 0), "past_tokens", 0)
        q = integer(r.get("query_tokens"), "query_tokens")
        if (p > 0) != (phase == "chunk") or q > 32768 or worker and (p % 16 or q < 2 or p + q > 8192):
            raise ValueError("phase/history mismatch or out of range token count")
        past[r["id"]] = p
        lengths.append(q)
    if worker and (len(set(past.values())) != 1 or len(set(lengths)) != 1 or sum(lengths) > 8192):
        raise ValueError("worker requires uniform batches within 8192 new tokens")
    return f, phase, h, target, worker, past, lengths


def kda(lens, h, sm, get, checkpoint, tensor, scalar):
    b = len(lens)
    streams = b * h
    grid = ceil(sum(lens) / 16) + b
    split = 2 * streams <= sm
    full = sum(q // 16 for q in lens) * h
    active = sum(ceil(q / 16) for q in lens) * h
    scratch = active * WORKSPACE_TILE
    prep = get("prepare_fill") + get("prepare_sm") * active / sm * scalar
    # Independent head CTAs can co-reside in pairs. A partial last wave
    # needs the dual-residency time if any SM takes a second CTA.
    dual, single = divmod(ceil(streams / sm), 2)

    def wave(q, prefix):
        step, tail = divmod(q, 16)
        us = get(prefix + "first") * scalar
        if step > 1:
            us += get(prefix + "step") * (step - 1) * tensor
        if tail:
            us += get("split_tail" if split else "tail") * (tail - 1) * scalar
            if step:
                us += get(prefix + "step") * tensor
        return us

    prop = 0
    for count, prefix in ((dual, "dual_"), (single, "split_" if split else "")):
        if count:
            prop += count * max(wave(q, prefix) for q in lens)
    if checkpoint:
        prop *= get("checkpoint_ratio")
    state = streams * STATE
    n = sum(lens) * h
    # BF16 Q,K,G,beta and prepared workspace. V and output at recurrence.
    stages = [
        ("prepare", [grid, h, 1], prep, n * (3 * 256 + 2) + scratch),
        ("propagate", [h * (1 + split), b, 1], prop, scratch + 512 * n + (2 + bool(checkpoint)) * state),
    ]
    return stages, dict(
        backend="flashkda",
        workspace_bytes=grid * h * WORKSPACE_TILE,
        scratch_write_bytes=scratch,
        scratch_read_bytes=scratch,
        inner=16,
        full_head_tiles=full,
        value_rows=64 if split else 128,
        waves=dual + single,
        checkpoint_offset=checkpoint,
    )


def cp_length(total, h, sm):
    # FlashInfer varlen wrapper uses total tokens as the longest-sequence bound.
    if ceil(total / 512) * h * 2 < sm:
        return 64 * ceil(sqrt(total / 64))
    return 512 * ceil(ceil(total / 512) / max(1, sm // h))


def gdn(lens, h, sm, get, tensor, scalar, bandwidth):
    b, n = len(lens), sum(lens)
    streams = b * h
    state = streams * STATE
    steps = ceil(max(lens) / 64)
    vectors = n * ((2 * 16 + 2 * h) * 256 + 8 * h)
    if streams * 4 >= sm:
        waves = ceil(streams / sm)
        # One launch startup. The readout probe already admits 32 states
        # per wave. Account for the remaining streams sharing the memory path.
        cost = get("ut") * scalar + waves * get("readout") * tensor
        if streams > 32 * waves:
            cost += (streams - 32 * waves) * get("stream") * bandwidth
        if steps > 1:
            cost += waves * (steps - 1) * get("step") * tensor
        return [("chunked", [min(streams, sm), 1, 1], cost, vectors + 2 * state)], dict(
            backend="flashinfer_chunked",
            waves=waves,
            inner=64,
            workspace_bytes=0,
            scratch_write_bytes=0,
            scratch_read_bytes=0,
        )
    cp = cp_length(n, h, sm)
    segments = max(ceil(q / cp) for q in lens)
    active = sum(ceil(q / cp) for q in lens) * h
    tiles = sum(ceil(q / 64) for q in lens) * h
    waves = ceil(active / sm)
    extra = min(steps, cp // 64) - 1
    repeat = get("step") * extra * tensor if extra else 0
    ut = get("ut") * scalar
    if tiles > sm:
        ut += get("ut_sm") * (ceil(tiles / sm) - 1) * tensor
    transfer = get("transfer") * tensor
    fixup = get("fixup") * scalar
    readout = get("readout") * tensor
    if segments > 1:
        fixup += get("fixup_step") * (segments - 1) * tensor
        readout += transfer

    def parallel(first):
        if waves == 1:
            return first + repeat
        # Short segments release their SM early. Assign the next CTA to the
        # earliest free SM instead of charging a full second wave of long CTAs.
        ready = [0.0] * sm
        for q in lens:
            for i in range(0, q, cp):
                duration = first + (ceil(min(cp, q - i) / 64) - 1) * get("step") * tensor
                for _ in range(h):
                    heapreplace(ready, ready[0] + duration)
        return max(ready)

    grid = [ceil(n / cp) * h, b, 1]
    t = tiles * 64 * 64 * 2
    m = active * STATE
    stages = [
        ("ut", [ceil(n / 64) * h, b, 1], ut, t + n * (16 * 256 + h * 8)),
        ("transfer", grid, parallel(transfer), t + 2 * m + n * ((16 + h) * 256 + 8 * h)),
        ("fixup", [2 * streams, 1, 1], fixup, 3 * m + state),
        ("readout", grid, parallel(readout), t + m + vectors + state),
    ]

    def bound(size):
        return b + (n - b) // size

    return stages, dict(
        backend="flashinfer_cp",
        cp_length=cp,
        segments=segments,
        inner=64,
        waves=waves,
        workspace_bytes=h * (bound(64) * 8192 + 3 * bound(cp) * STATE) + state,
        scratch_write_bytes=t + 3 * m,
        scratch_read_bytes=2 * t + 3 * m,
    )


def schedule(stages, rates):
    # Launch barriers serialize kernels. Within a kernel, independent CTA
    # service and streaming traffic issue concurrently.
    ops = []
    details = []
    deps = ()
    for name, grid, compute, volume in stages:
        bounds = dict(pipeline=compute, **{k: volume / r for k, r in rates.items()})
        tasks = []
        for k, us in bounds.items():
            key = name + "." + k
            ops.append(PhysicalOp(key, name, "grid", ResourceDemand(k, us, "us"), deps))
            tasks.append(key)
        deps = tuple(tasks)
        details.append(
            dict(
                stage=name,
                grid=grid,
                service_us=bounds,
                bytes=volume,
                us=max(bounds.values()),
                limiting_service=max(bounds, key=bounds.get),
            )
        )
    plan = KernelPlan(
        "rm20",
        tuple(Resource(k, "us") for k in ("pipeline", *rates)),
        (Workgroup("grid", "native"),),
        tuple(ops),
    )
    answer = solve(plan)
    timeline = [
        dict(
            stage=o.id,
            deps=o.deps,
            start_us=answer.intervals[o.id].start_us,
            end_us=answer.intervals[o.id].end_us,
        )
        for o in ops
    ]
    return answer.makespan_us, details, timeline


def state_chain(request_id, start, q, geometry, checkpoint):
    """Logical state edges inside compound services, with no extra kernel time."""
    width = geometry["inner"]
    cp = geometry.get("cp_length")
    edges = []
    for pos in range(0, q, width):
        valid = min(width, q - pos)
        edges.append(
            dict(
                read=start + pos,
                write=start + pos + valid,
                valid=valid,
                segment=pos // cp if cp else 0,
                triangular_pairs=valid * (valid + 1) // 2 if width > 1 else 0,
                checkpoint=pos + valid == checkpoint,
            )
        )
    return dict(
        id=request_id,
        from_version=start,
        to_version=start + q,
        serial_tiles=len(edges),
        checkpoint_version=start + checkpoint if checkpoint else None,
        tiles=edges,
    )


def predict(spec, hw, *, trace=False):
    try:
        f, phase, h, target, worker, past, lengths = parse(spec)
    except (TypeError, ValueError) as e:
        return dict(status="unsupported", reason=str(e))
    profile = read_profile("chunk_resource.json")
    if profile["kind"] != "rm20" or profile["resource_id"] != hw["id"]:
        raise ValueError("incompatible RM20 resource profile")
    src, dst = target_specs()["b200"], target_specs()[target]
    sm = dst["sm"]

    def ratio(key):
        return src[key] / dst[key]

    scalar = ratio("scalar_flops_s") * sm / src["sm"]
    tensor = ratio("dense_bf16_flops_s") * sm / src["sm"]
    rates = dict(
        hbm=stream_rate(hw, "hbm", 16384, src["sm"]) / ratio("dram_bytes_s"),
        l2=stream_rate(hw, "l2", 16384, src["sm"]) / ratio("scalar_flops_s"),
    )
    params = {"hbm.16384.148", "l2.16384.148"}
    aux = set()

    def get(key):
        params.add(f + "." + key)
        return profile[f][key]

    def side(key, units):
        if key != "export":
            key = f + "_" + key
        aux.update((key + ".fill", key + ".step"))
        if key == "gdn_packed_conv":
            fill, rate = read_profile("gdn_packed.json")["stages"]["conv"]
        else:
            fill, rate = profile["aux"][key]
        return fill + rate * units * ratio("dram_bytes_s")

    b = len(lengths)
    chunks = [lengths]
    historical = worker and phase == "chunk"
    if historical and f == "gdn":
        chunks = [[n] * b for n in gdn_chunk_parts(lengths[0])]
    steps = []
    for lens in chunks:
        checkpoint = (lens[0] - 1) // 16 * 16 if historical and f == "kda" else 0
        if worker and lens[0] == 1:
            decode = recurrent.predict(
                dict(
                    family=f,
                    execution="vllm_worker",
                    target_spec=target,
                    requests=[dict(id=i, past_tokens=p) for i, p in past.items()],
                ),
                hw,
                trace=trace,
            )
            geometry = dict(
                backend="packed_decode", inner=1, workspace_bytes=0, decode_profile_id=decode["profile_id"]
            )
            params.update(decode["active_parameters"])
            time = decode["latency_us"]
            stages = [dict(stage="packed", grid=decode["geometry"]["grid"], us=time)]
            timeline = decode.get("trace")
        else:
            if f == "kda":
                work, geometry = kda(lens, h, sm, get, checkpoint, tensor, scalar)
            else:
                work, geometry = gdn(lens, h, sm, get, tensor, scalar, ratio("dram_bytes_s"))
            time, stages, timeline = schedule(work, rates)
        inner = geometry["inner"]
        full = sum(q // inner for q in lens)
        tails = [q % inner for q in lens]
        pairs = full * inner * (inner + 1) // 2 + sum(r * (r + 1) // 2 for r in tails)
        step = dict(
            **geometry,
            lengths=lens,
            latency_us=time,
            stages=stages,
            state_read_bytes=b * h * STATE,
            state_write_bytes=b * h * STATE,
            checkpoint_bytes=b * h * STATE if checkpoint else 0,
            logical_chunks=sum(ceil(q / 64) for q in lens),
            tiles=full + sum(bool(r) for r in tails),
            tail_tokens=tails,
            triangular_pairs=h * pairs if inner > 1 else 0,
        )
        if worker:
            if f == "kda":
                conv = 3 * side("conv", sum(lens) * h)
            elif lens[0] == 1:
                conv = side("packed_conv", decode["geometry"]["graph_batch"] * (32 + h) * 128)
            else:
                conv = side("conv", sum(lens) * (32 + h))
            step["auxiliary_us"] = dict(
                conv=conv,
                output_gate=side("gate", sum(lens) * h),
                export=side("export", b) if checkpoint else 0,
            )
        if trace:
            step["trace"] = timeline
            step["state_transitions"] = [
                state_chain(i, p, q, geometry, checkpoint)
                for (i, p), q in zip(past.items(), lens, strict=True)
            ]
        past = {i: p + q for (i, p), q in zip(past.items(), lens, strict=True)}
        steps.append(step)
    return dict(
        status="estimated",
        family=f,
        phase=phase,
        route="native_prefill",
        boundary="core",
        execution="vllm_worker" if worker else "prepared",
        target_spec=target,
        conditional_transfer=target != "b200",
        profile_id=profile["id"],
        hardware_profile_id=hw["id"],
        steps=steps,
        state_versions=past,
        latency_us=sum(s["latency_us"] for s in steps),
        active_parameters=sorted(params),
        calibrated_parameters=len(params),
        auxiliary_parameters=sorted(aux),
    )
