"""Replay frozen predictions and measure local sensitivity, without fitting."""

from collections import defaultdict
from copy import deepcopy
from functools import partial
from math import isclose
from statistics import median
from unittest.mock import patch

from attention_sim.hardware.loader import read_profile
from attention_sim.paths.deepseek_v4 import worker_module as v4
from attention_sim.paths.deepseek_v41 import worker_module as v41
from attention_sim.hardware.resource import load_resource

# Positive/negative nonzero fitted scalars only. Exclude geometry, launch choices,
# inventory, interpolation axes, diagnostic measurements, counters and provenance.
FIELDS = {
    "hardware": "memory",
    "scan": "scan",
    "v4_decode": "main combine",
    "v4_csa": "map_us",
    "v4_csa_indexer": "buffer_clear_us empty_scan_us selector",
    "v4_compressor": "routes graph_gap_us",
    "v4_worker_module": "local cublas_protocol projection_refill_fraction prepare_contention publication_contention input_contention indexer_handoff_us single_input_handoff_us",
    "v41_decode": "warm cold map_us c1_dense_tile_us",
    "v41_indexer": "stages",
    "v41_compressor": "stages graph_gap_us",
    "v41_module": "local compressor_projection index_context_us gaps context",
    "v41_replay": "rates",
    "gemm_bf16": "tensor memory packet_bandwidth cache tma_ready_us tmem_us launch_us epilogue_us reduction reduce_bytes_per_us",
    "gemm_fp8_block": "core hbm_bytes_per_us",
}


def leaves(obj, key, path):
    value = obj[key]
    if isinstance(value, (dict, list)):
        for k in value if isinstance(value, dict) else range(len(value)):
            if k not in ("blocks", "widths", "ratios"):
                yield from leaves(value, k, f"{path}.{k}")
    elif type(value) in (int, float) and value:
        yield path, obj, key


def parameters(profiles):
    for label, p in profiles.items():
        for field in FIELDS[label].split():
            yield from leaves(p, field, f"{label}.{field}")


def cases(name, panel, f, hw, p, deps):
    """Call the same estimate functions used at freeze, on published profiles."""
    model = panel.model
    for i, r in enumerate(f.get("cases", f.get("rows"))):
        if name == "v41_module":
            for role, forecast in r["forecasts"].items():
                args = model.parse(panel.spec(role, r["past"]), p["graph_batches"])
                yield (
                    forecast["route"],
                    i,
                    forecast["latency_us"],
                    partial(model.estimate, *args, hw, p, deps),
                )
            continue
        if name == "v4_decode":
            d = model.Decode(r["variant"], tuple(r["past"]), r["cache"])
            call = partial(model.estimate, d, hw, p, probe_width=r.get("probe_width"))
            route = r["route"] if "route" in r else r["variant"]
        elif name == "v4_csa":
            call = partial(model.estimate, model.shape(panel.intent(r)), hw, deps["decode"], p)
            route = r.get("group", "csa")
        elif name == "v4_csa_indexer":
            spec = dict(panel.base_spec("csa", r["past"]), boundary="indexer", cache=r["cache"])
            call = partial(model.estimate, model.shape(spec), hw, deps["scan"], p)
            route = model.selector_group(r["kernel"])
        elif name == "v4_compressor":
            route = r["route"]
            call = partial(model.estimate, route, tuple(r["past"]), hw, p)
        elif name == "v4_worker_module":
            route = r["variant"]
            call = partial(model.estimate, route, tuple(r["past"]), hw, p, deps)
        elif name == "v41_replay":
            rows = model.requests(panel.spec(r["lengths"], r["hit"]))
            call = partial(model.estimate, rows, p, hw)
            route = "split" if r["forecast"]["decoder_graph_tokens"] else "whole"
        else:
            if name == "v41_decode":
                d = panel.parse_case(r["spec"], r, p)
                route = r["forecast"]["variant"] + "_" + d.cache
            else:
                d = (
                    model.shape(r["spec"])
                    if name == "v41_indexer"
                    else model.shape(r["spec"], p["graph_batches"])
                )
                route = r["forecast"]["route"]
            call = partial(model.estimate, d, hw, p)
        expected = r["resource"]["total"] if "resource" in r else r.get("forecast", r)["latency_us"]
        yield route, i, expected, call


def inputs(name, model, hw):
    p = read_profile(model.PROFILE)
    deps = {}
    sources = {"hardware": hw, name: p}
    if name.startswith("v4_"):
        deps = v4.resources(hw)
        for k, key in (
            ("decode", "v4_decode"),
            ("scan", "scan"),
            ("compression", "v4_compressor"),
            ("csa", "v4_csa"),
            ("indexer", "v4_csa_indexer"),
        ):
            if name == "v4_worker_module" or (name, key) in (
                ("v4_csa", "v4_decode"),
                ("v4_csa_indexer", "scan"),
            ):
                sources[key] = deps[k]
    elif name == "v41_module":
        deps = v41.profiles(hw)
        sources.update(
            v41_decode=deps["core"], v41_compressor=deps["compressor"], v41_indexer=deps["indexer"]
        )
    return p, deps, sources


def outputs(result):
    timings = result.get("stages_us", result["service_us"])
    return (result["latency_us"], *timings.values())


def sensitivity(jobs, sources, baseline):
    # Perturb a parameter once across the entire panel. Recompute GEMMs only
    # when changing a GemmSim input, never reuse a baseline cache for those.
    active = [set() for _ in jobs]
    critical = [0 for _ in jobs]
    for path, obj, key in parameters(sources):
        value = obj[key]
        gemm = path.startswith("gemm_")
        try:
            obj[key] = value * 1.0001
            if gemm:
                v4.linear_core.cache_clear()
            for j, (_, _, expected, run) in enumerate(jobs):
                actual = outputs(run())
                if not isclose(actual[0], expected, rel_tol=1e-12, abs_tol=1e-12):
                    critical[j] += 1
                    active[j].add(path)
                elif any(
                    not isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
                    for x, y in zip(actual, baseline[j], strict=True)
                ):
                    active[j].add(path)
        finally:
            obj[key] = value
            if gemm:
                v4.linear_core.cache_clear()
    return active, critical


def audit(name, panel, f):
    hw = load_resource()
    p, deps, sources = inputs(name, panel.model, hw)
    jobs = list(cases(name, panel, f, hw, p, deps))
    baseline = [outputs(run()) for _, _, _, run in jobs]
    for (route, i, expected, _), values in zip(jobs, baseline, strict=True):
        if not isclose(values[0], expected, rel_tol=1e-12):
            raise ValueError(f"published {name}/{route} differs from frozen forecast at row {i}")
    if name == "v4_worker_module":
        # The library caches its profiles. Only perturb independent private copies.
        gemms = {dtype: deepcopy(v4.gemm_profile(dtype)) for dtype in ("bf16", "fp8_block")}
        sources.update({f"gemm_{dtype}": v for dtype, v in gemms.items()})
        with patch.object(v4, "gemm_profile", gemms.__getitem__):
            active, critical = sensitivity(jobs, sources, baseline)
    else:
        active, critical = sensitivity(jobs, sources, baseline)
    counts = defaultdict(list)
    examples = {}
    totals = defaultdict(list)
    for (route, i, _, _), used, count in zip(jobs, active, critical, strict=True):
        totals[route].append(count)
        counts[route].append(len(used))
        if route not in examples or len(used) > len(examples[route]["fields"]):
            examples[route] = dict(row=i, fields=sorted(used))
    result = dict(
        reproduced=len(jobs),
        by_route={
            k: dict(
                n=len(v),
                minimum=min(v),
                median=median(v),
                maximum=max(v),
                latency_only_range=[min(totals[k]), max(totals[k])],
                example_max=examples[k],
            )
            for k, v in counts.items()
        },
    )
    if name == "v41_module":
        # Compare an exact latency-only consolidation with dropping the same
        # costs. Neither experiment changes a published profile or a trace.
        context = p["context"]
        offsets = ("input_context", "prepare_context", "output_context")
        total = sum(context[key] for key in offsets)
        for key in offsets:
            context[key] = 0.0

        def delta():
            return max(abs(run()["latency_us"] - expected) for _, _, expected, run in jobs)

        removed = delta()
        context["output_context"] = total
        result["ablation"] = dict(offsets=offsets, drop_max_delta_us=removed, merge_max_delta_us=delta())
    return result
