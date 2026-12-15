"""Single-stream SM100 vLLM KDA/GDN module, projection input to projection output."""

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.migration.worker import target_specs
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.delta import chunk, recurrent
from attention_sim.paths.delta.projection import WEIGHTS, hardware, projection
from attention_sim.solvers.resource import solve


def graph(tokens, decode):
    if decode or tokens <= 16:
        m = next(n for n in recurrent.GRAPH if n >= tokens)
        return m, "FULL" if decode else "PIECEWISE"
    return tokens, "NONE"


def schedule(steps, trace):
    # The observed TP1 implementation has no auxiliary projection stream.
    ops = []
    for i, step in enumerate(steps):
        for key, us in step["service_us"].items():
            deps = (ops[-1].id,) if ops else ()
            ops.append(PhysicalOp(f"{i}.{key}", key, "layer", ResourceDemand("main", us, "us"), deps))
    plan = KernelPlan("delta_module", (Resource("main", "us"),), (Workgroup("layer", "worker"),), tuple(ops))
    result = solve(plan)
    timeline = (
        [
            dict(
                id=o.id,
                stream="main",
                deps=o.deps,
                start_us=result.intervals[o.id].start_us,
                end_us=result.intervals[o.id].end_us,
            )
            for o in ops
        ]
        if trace
        else None
    )
    return result.makespan_us, timeline


def state_services(f, profile, used, ratio, hbm, gemm, cells):
    """One publication service for FP32 state and byte accounting for layouts."""
    def primitive(key, units=None):
        used.add("gdn.pointwise")
        fill = profile["gdn"]["pointwise"]
        if key == "pointwise":
            return fill
        if key == "single_read":
            # One indexed gather reads the entire FP32 state and materializes
            # a private copy. Reuse the indexed writer's setup and two passes.
            return primitive("publish", 2)
        if key == "publish":
            # The same indexed FP32 state writer publishes 32 or 96 heads.
            used.update(("gdn.publish.fill", "gdn.publish.step"))
            setup, step = profile["gdn"]["publish"]
            return setup + units * (3 if f == "kda" else 1) * step * ratio
        if key in ("read", "zero"):
            state = (96 if f == "kda" else 32) * recurrent.STATE
            return fill + units * state * (2 if key == "read" else 1) / hbm
        if key in ("pack", "beta"):
            return fill + units * (4 * 8192 if key == "pack" else 4 * 96) / hbm
        raise ValueError("unknown state service")
    return primitive


def vector_services(shared, primitive, hbm, ratio):
    shared.difference_update(k + "." + t for k in ("gdn_gate", "kda_gate", "gdn_packed_conv")
                             for t in ("fill", "step"))

    def auxiliary(key, units):
        # Gate reads two BF16 vectors and writes one. The four-tap packed
        # convolution reads the history and input and publishes state + output.
        size = units * (2 * (4 + 3 + 1) if key == "gdn_packed_conv" else 128 * 6)
        return primitive("pointwise") + size / hbm

    return auxiliary


def convolution(family, side, n, b, hbm, shared):
    key = family + "_conv"
    shared.discard(key + ".step")
    setup = read_profile("chunk_resource.json")["aux"][key][0]
    # Three separate KDA streams, one packed GDN stream. Four BF16 taps,
    # one output per token and a final three-value state per sequence.
    streams, heads = (3, 96) if family == "kda" else (1, 64)
    return streams * (setup + (5 * n + 3 * b) * heads * 128 * 2 / hbm)


def predict(spec, hw, *, trace=False):
    if spec.get("execution") != "vllm_worker" or spec.get("phase") not in ("decode", "prefill", "chunk"):
        return dict(status="unsupported", reason="requires a TP1 BF16 worker phase")
    f, phase = spec["family"], spec["phase"]
    decode = phase == "decode"
    base = recurrent if decode else chunk
    core = base.predict(dict(spec, boundary="core"), hw, trace=trace)
    if core["status"] == "unsupported":
        return core
    target = core["target_spec"]
    try:
        gemm = hardware(target)
    except ImportError:
        return dict(status="unsupported", reason="requires gemm-sim with BF16 library profiles")
    profile = read_profile("delta_module_resource.json")
    if (
        profile["kind"] != "rm21"
        or profile["hardware"] != hw["id"]
        or any(read_profile(name + ".json")["id"] != key for name, key in profile["shared"].items())
    ):
        raise ValueError("incompatible delta module calibration")
    b = len(spec["requests"])
    src, dst = target_specs()["b200"], target_specs()[target]
    ratio = src["dram_bytes_s"] / dst["dram_bytes_s"]
    hbm = stream_rate(hw, "hbm", 16384, src["sm"]) / ratio
    used = set()
    shared = set(core["active_parameters"]) | set(core.get("auxiliary_parameters", ()))
    shared.add("hbm.16384.148")
    cells = set()

    primitive = state_services(f, profile, used, ratio, hbm, gemm, cells)

    auxiliary = vector_services(shared, primitive, hbm, ratio)

    parts = (
        [dict(lengths=[1] * b, backend=core["route"], latency_us=core["latency_us"])]
        if decode
        else core["steps"]
    )
    steps = []
    kda = f == "kda"
    for part in parts:
        n = sum(part["lengths"])
        single = part["lengths"][0] == 1
        m, mode = graph(n, single)
        services = {}
        projections = {}

        def add_projection(name):
            width, k = WEIGHTS[f][name]
            info, names = projection(target, m, width, k, hbm)
            cells.update(names)
            volume = 2 * width * k
            # An oversized weight must stream. This is a floor, never an
            # additional read on top of GemmSim's HBM and L2 services.
            floor = volume / hbm if volume > dst["l2_bytes"] else 0
            services[name] = max(info["us"], floor)
            projections[name] = dict(
                m=m,
                n=width,
                k=k,
                weight_bytes=volume,
                weight_floor_us=floor,
                gemm_us=info["us"],
                dominant=info["dominant"],
                schedule=list(info["schedule"]),
            )

        for role in WEIGHTS[f]:
            if role != "output":
                add_projection(role)
        side = part.get("auxiliary_us", {})
        if not kda:
            fill = primitive("pointwise")
            services["ba_layout"] = fill + 2 * 64 * m / hbm
            services["clear"] = fill + m * 8192 / hbm
        if single:
            if not kda:
                services["conv"] = auxiliary("gdn_packed_conv", m * 8192)
        else:
            services["conv"] = convolution(f, side, n, b, hbm, shared)
            if not kda:
                services["post_conv"] = primitive("pack", n)
            if kda:
                services["state_gather"] = primitive("read" if phase == "chunk" else "zero", b)
                # Beta is a strided packed slice.
                services["beta_layout"] = primitive("beta", n)
            else:
                services["state_gather"] = (
                    primitive("single_read") if b == 1 else primitive("read", b)
                )
                services["decay"] = 2 * fill + 2 * n * 32 * 4 / hbm
        services["core"] = part["latency_us"]
        if not single:
            if side["export"]:
                services["export"] = side["export"]
            services["state_publish"] = primitive("publish", b)
            if not kda:
                services["output_copy"] = fill + 2 * n * 8192 / hbm
        if not (single and kda):
            services["output_gate"] = auxiliary("kda_gate" if kda else "gdn_gate", m * (96 if kda else 32))
        add_projection("output")
        steps.append(
            dict(
                m=m,
                mode=mode,
                tokens=n // b,
                backend=part["backend"],
                service_us=services,
                projections=projections,
                latency_us=sum(services.values()),
                core_covers=["conv", "recurrence", "output_gate"]
                if single and kda
                else ["recurrence", "readout"],
                state_bytes=b * (96 if kda else 32) * recurrent.STATE,
                checkpoint_offset=part.get("checkpoint_offset", 0),
            )
        )
    latency, timeline = schedule(steps, trace)
    answer = dict(
        status="estimated" if target == "b200" else "scenario",
        target_spec=target,
        family=f,
        phase=phase,
        execution="vllm_worker",
        boundary="module",
        route=core["route"],
        latency_us=latency,
        core_us=core["latency_us"],
        state_versions=core["state_versions"],
        steps=steps,
        coverage="TP1 GPU span per scheduled step, excluding host submission stalls and inter-step gaps",
        profile_id=profile["id"],
        gemm_profile_id=gemm["id"],
        hardware_profile_id=hw["id"],
        parameters=dict(module=sorted(used), shared=sorted(shared), gemm_selected=sorted(cells)),
        new_calibrated_parameters=len(used),
        calibrated_parameters=len(used) + len(shared) + len(cells),
    )
    if target != "b200":
        answer.update(
            measured_target=False,
            assumptions=[
                "same TP1 operator and graph policy",
                "target SM count, tensor and memory rates, inherited setup and cache fractions",
                "module streaming increments scale inversely with DRAM bandwidth",
                "BF16 projection with target-scaled SM100 services"
                if target.startswith("dv")
                else "BF16 projection with B300 specifications",
            ],
        )
    if trace:
        for step in steps:
            weights = sum(p["weight_bytes"] for p in step["projections"].values())
            n = step["state_bytes"]
            extra = n if step["checkpoint_offset"] else 0
            step["traffic"] = dict(
                weight_bytes=weights,
                weight_to_l2=weights / dst["l2_bytes"],
                logical_state_read_bytes=n,
                logical_state_write_bytes=n,
                checkpoint_state_bytes=extra,
                layout="value_key",
                state_storage="fp32",
            )
        answer.update(
            trace=timeline,
            core=core,
            critical_path=[o["id"] for o in timeline],
            stream_count=1,
            overlap_us=0.0,
            state_layout="value_key",
            count_scope="distinct active module and shared scalars plus shared BF16 projection services",
        )

    return answer
