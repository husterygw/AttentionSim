"""Conditional fixed-schedule projections. No target observations are fitted."""

from copy import deepcopy
from math import isfinite

from attention_sim.hardware.loader import digest
from attention_sim.hardware.migration.worker import target_specs
from attention_sim.hardware.resource import dense_profile, stream_rate
from attention_sim.paths.dsa.geometry import QK, TILE
from attention_sim.problem import Problem
from attention_sim.solvers.resource import solve

POLICIES = ("preserve_efficiency", "cap_sustained_rate")


def target_services(hardware, sparse, source, target, policy):
    if policy not in POLICIES:
        raise ValueError(f"unknown HBM transfer policy: {policy}")
    sm = target["sm"]
    if type(sm) is not int or sm < 2 or sm > source["sm"] or sm % 2:
        raise ValueError("unsupported two-CTA cluster inventory")
    if any(target[f] <= 0 for f in ("dram_bytes_s", "l2_bytes", "dense_bf16_flops_s", "scalar_flops_s")):
        raise ValueError("target requires positive physical resource specs")
    transferred = dict(
        hardware, inventory=dict(hardware["inventory"], sm_count=sm, l2_bytes=target["l2_bytes"])
    )
    ratio = target["dram_bytes_s"] / source["dram_bytes_s"]
    hbm = {}
    for packet, by_count in hardware["memory"]["hbm"].items():
        limit = by_count[str(source["sm"])] * ratio
        hbm[packet] = {
            n: rate * ratio if policy == "preserve_efficiency" else min(rate, limit)
            for n, rate in by_count.items()
        }
    # Source L2 rate at the target's active-CTA count is a proxy. The caller
    # keeps target occupancy and shared/cluster legality explicitly conditional.
    transferred["memory"] = dict(hardware["memory"], hbm=hbm)
    p = dict(sparse["services"])
    source_tensor, target_tensor = (x["dense_bf16_flops_s"] / x["sm"] for x in (source, target))
    old_tensor = p["tensor_tile_us"]
    p["tensor_tile_us"] *= source_tensor / target_tensor
    p["soft_scores_per_us"] *= target["scalar_flops_s"] / source["scalar_flops_s"]
    p["retained_kv_bytes"] = int(p["retained_kv_bytes"] * target["l2_bytes"] / source["l2_bytes"])
    p["map_rows_per_us"] *= min(sm / source["sm"], ratio)
    issue = p["gather_bytes_per_cluster_us"]
    old_l2 = min(issue, stream_rate(hardware, "l2", 32768, source["sm"]) / (source["sm"] // 2))
    next_l2 = min(issue, stream_rate(transferred, "l2", 32768, sm) / (sm // 2))
    # Preserve the independent fill residual and replace its tensor and K-copy parts.
    p["first_fill_us"] += p["tensor_tile_us"] - old_tensor + TILE * 2 * QK * (1 / next_l2 - 1 / old_l2)
    return transferred, dict(sparse, services=p)


def check_target(dst, *, smem=0, columns=0, cluster=1):
    if dst.get("isa", "sm100") != "sm100" or type(dst["sm"]) is not int or not 1 <= dst["sm"] <= 148:
        raise ValueError("unsupported ISA or SM inventory")
    if any(
        not isfinite(dst[k]) or dst[k] <= 0
        for k in ("l2_bytes", "dram_bytes_s", "dense_bf16_flops_s", "scalar_flops_s")
    ):
        raise ValueError("invalid target throughput or capacity")
    if (
        type(cluster) is not int
        or cluster <= 0
        or smem > dst.get("shared_bytes_per_sm", 233472)
        or columns > dst.get("tmem_columns", 512)
        or cluster > dst.get("max_cluster", 8)
        or dst["sm"] % cluster
    ):
        raise ValueError("unsupported SMEM, TMEM or cluster placement")


def adapt(hw, src, dst, policy):
    """One CTA per SM for fixed recipes. L2 uses the active-CTA proxy."""
    sm = dst["sm"] / src["sm"]
    dram = dst["dram_bytes_s"] / src["dram_bytes_s"]
    tensor = src["dense_bf16_flops_s"] / dst["dense_bf16_flops_s"]
    scalar = src["scalar_flops_s"] / dst["scalar_flops_s"]
    ratios = dict(tensor=tensor, scalar=scalar, tile=tensor * sm, online=scalar * sm, dram=dram)
    hw = deepcopy(hw)
    hw["inventory"].update(sm_count=dst["sm"], l2_bytes=dst["l2_bytes"])
    for points in hw["memory"]["hbm"].values():
        cap = points[str(src["sm"])] * dram
        for key, rate in points.items():
            points[key] = rate * dram if policy == "preserve_efficiency" else min(rate, cap)
    return hw, ratios


def fixed(spec, hw, r, options):
    from attention_sim.paths.dense.fixed import predict_dense

    problem = Problem.parse(spec)
    route = hw["routes"][problem.route]
    if problem.route == "prefill" and "prefill" in hw:
        params = hw["prefill"]
        for k in ("mma", "online_to_p", "final_stats"):
            params["phases"][k] *= r["tile" if k == "mma" else "online"]
        for row in params["steady"].values():
            row["pipe"] *= r["tile"]
            row["online"] *= r["online"]
        return predict_dense(problem, hw, trace=options.trace, solver=options.solver)
    # Preserve setup/barrier and subtract the common loop before changing
    # exposed online time. Do not scale the launch with FLOP throughput.
    for name, table in route["phases_us"].items():
        for key, value in table.items():
            barrier = route["phases_us"]["barrier"][key]
            if name in ("qk", "pv"):
                table[key] = barrier + max(0.0, value - barrier) * r["tile"]
            if name in ("online_to_p", "final_stats"):
                table[key] *= r["online"]
    for geo, grid in route["compound"]["stats"].items():
        for k, cell in grid.items():
            common = route["compound"]["common"][geo][k]["step_us"]
            cell["step_us"] = common + (cell["step_us"] - common) * r["online"]
            route["compound"]["pipe"][geo][k]["step_us"] *= r["tile"]
    if "steady" in hw:
        hw["steady"]["online_exposed_us"] *= r["online"]
    return predict_dense(problem, hw, trace=options.trace, solver=options.solver)


def paged(spec, hw, r, trace):
    from attention_sim.paths.dense import paged as bf
    from attention_sim.paths.dense import paged_fp8 as fp

    model = fp if spec.get("kv_dtype") == fp.FORMAT else bf
    p = model.load_worker_profile(hw)
    case = bf.spec_shape(dict(spec, kv_dtype="bf16"))
    path = p["dispatch"][str(case.batch)]
    work = model.traffic(case, hw, p["cache"])
    plan, active = bf._plan(case, hw, p, path, work, ratios=r)
    result = solve(plan)
    output = dict(latency_us=result.makespan_us, traffic=work, modeled_active_ctas=active)
    if trace:
        output["trace"] = [dict(stage=o.label, **vars(result.intervals[o.id])) for o in plan.ops]
    return output


def run(spec, hw, r, base, options):
    family = spec.get("family", "dense")
    trace = options.trace
    if family == "dense":
        if spec.get("execution") == "vllm_worker":
            return paged(spec, hw, r, trace)
        return fixed(spec, hw, r, options)
    if family == "mla" and spec.get("execution") == "vllm_worker":
        if "history_chunks" in base:
            from attention_sim.paths.mla import worker_expanded as model

            # FA4 core only. A portable projection path would also need the
            # target GEMM schedule for the enclosing forward_mha boundary.
            if base["boundary"] != "core":
                raise ValueError("expanded MLA projection requires target GEMM dispatch")
            p = model.release_profile(hw)
            c = model.parse(dict(spec, kv_dtype="bf16"))
            stages, _ = model.recipe(c, hw, p["gemm_grid"])
            for k, coeff in p["services"].items():
                if k.startswith(("fa4_", "current_", "history_")):
                    coeff[2] *= r["tensor"]
                    coeff[3] *= r["scalar"]
                elif k in ("copy", "merge", "prepare", "combine"):
                    coeff[-1] /= r["dram"]
            timeline, ops = model.execute([s for s in stages if model.core_stage(s)], p, trace=trace)
            return dict(latency_us=sum(s["duration_us"] for s in timeline), stages=timeline, trace=ops)
        from attention_sim.paths.mla import worker_bf16 as worker_mla

        if spec.get("kv_dtype", "bf16") != "bf16":
            raise ValueError("absorbed FP8 requires a validated source dispatch")
        p = worker_mla.load_worker_profile(hw)
        for cell in p["main"].values():
            cell["steady_tile_us"] *= r["tile"]
        return worker_mla.predict(spec, hw, p, trace=trace)
    if family == "dsa" and spec.get("boundary") == "indexer":
        if spec.get("phase") == "prefill":
            from attention_sim.paths.dsa import prefill_indexer_resource as model

            p = model.load_prefill_profile(hw)
            for k in ("tile_us", "split_us"):
                p["scan"][k] *= r["tile"]
            p["topk"]["row_wave_us"] *= r["online"]
            p["topk"]["per_million_scores_us"] *= r["scalar"]
        else:
            from attention_sim.paths.dsa import decode_indexer as model

            p = model.load_indexer_profile(hw)
            p["scan"]["split_service_us"] *= r["tile"]
            for cell in p["selection"].values():
                cell["service_us"][1:] = [v * r["online"] for v in cell["service_us"][1:]]
        return model.predict(spec, hw, p, trace=trace)
    if family == "deepseek_v4" and base["boundary"] == "core":
        from attention_sim.paths.deepseek_v4 import csa as v4_csa
        from attention_sim.paths.deepseek_v4 import decode as v4_decode

        p = v4_decode.load_decode_profile(hw)
        p["main"]["tile_us"] *= r["tile"]
        if spec["variant"] == "csa":
            return v4_csa.predict(spec, hw, p, v4_csa.load_csa_profile(hw, p), trace=trace)
        return v4_decode.predict(spec, hw, p, trace=trace)
    if family == "deepseek_v41" and base["boundary"] == "core":
        from attention_sim.paths.deepseek_v41 import decode as v41_decode

        p = v41_decode.load_profile(hw)
        for cell in p["warm"].values():
            cell["kv_tile_us"] *= r["tile"]
        return v41_decode.estimate(v41_decode.shape(spec, p["graph_batches"]), hw, p, trace=trace)
    raise ValueError("target dispatch unavailable at this boundary")


def project(spec, target, hardware, options, base):
    from attention_sim.paths.dsa.execute import load_sparse_profile, predict_sparse

    src, dst = (target_specs()[k] for k in ("b200", target))
    source = dense_profile(hardware)
    sparse = spec.get("family") == "dsa" and spec.get("boundary", "core") == "core"
    module = spec.get("family") == "deepseek_v41" and base.get("boundary") == "module"
    results = {}
    try:
        if not module and base.get("boundary") not in ("core", "indexer"):
            raise ValueError("target dispatch unavailable at this boundary")
        route = (
            source["routes"].get(base.get("route", "").removeprefix("cutlass_"), {})
            if isinstance(base.get("route"), str)
            else {}
        )
        if module:
            from attention_sim.paths.deepseek_v41 import resources

            # MegaAttention launches 512 threads with 128 registers per thread.
            if dst.get("registers_per_sm", 65536) < 512 * 128:
                raise ValueError("insufficient registers for MegaAttention")
        check_target(
            dst,
            smem=(230400 if spec["compress_ratio"] else 228352)
            if module
            else route.get("compiled_shared_bytes", 0),
            columns=512 if route else 0,
            cluster=2 if sparse else base.get("cluster_size", 1),
        )
        for policy in POLICIES:
            if module:
                value = resources.scenario(spec, source, src, dst, policy, trace=options.trace)
            elif sparse:
                services = target_services(source, load_sparse_profile(source), src, dst, policy)
                value = predict_sparse(spec, hardware, options, services=services)
            else:
                hw, r = adapt(source, src, dst, policy)
                value = run(spec, hw, r, base, options)
            if "latency_us" not in value:
                raise ValueError(value.get("reason", "unsupported target schedule"))
            results[policy] = value
    except (ValueError, FileNotFoundError) as error:
        return dict(engine="resource", status="unsupported", reason=str(error))
    point = results[POLICIES[0]]
    return dict(
        engine="resource",
        status="scenario",
        target_spec=target,
        target_id=digest(dst),
        source_profile_id=base.get("profile_id"),
        source_hardware_id=source["id"],
        source_steady_id=base.get("steady_profile_id"),
        validation_scope="conditional_same_schedule",
        assumed_limits=[
            k for k in ("isa", "shared_bytes_per_sm", "tmem_columns", "max_cluster") if k not in dst
        ],
        family=spec.get("family", "dense"),
        boundary=base["boundary"],
        latency_us=point["latency_us"],
        source_latency_us=base["latency_us"],
        policies_us={k: v["latency_us"] for k, v in results.items()},
        assumptions=[
            "SM100 same kernel, occupancy limits and launch",
            "L2 rate at active CTA count",
            "BF16 and scalar throughput proxies",
            "target memory latency unknown",
        ]
        + (
            [
                "MXFP8 scales with BF16, L2 and clock with scalar rate per SM",
                "B200 launch, synchronization and page latency retained",
                "direction and bottleneck diagnostics are experimental",
            ]
            if module
            else []
        ),
        **{
            k: point[k]
            for k in ("traffic", "geometry", "work", "trace", "solver", "service_us", "modeled_active_ctas")
            if k in point
        },
    )
