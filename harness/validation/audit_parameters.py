"""Single-call access and sensitivity on private copies of the frozen inputs."""

import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import partial
from math import isclose
from statistics import median
from unittest.mock import patch

from attention_sim.hardware import resource as profile
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.delta import chunk, recurrent, speculative
from attention_sim.paths.delta import module as delta_module
from attention_sim.paths.delta import projection as delta_projection
from attention_sim.paths.dense import fixed as dense
from attention_sim.paths.dense import paged as worker_paged
from attention_sim.paths.dense import paged_fp8 as worker_paged_fp8
from attention_sim.paths.dsa import decode_indexer as dsa_indexer
from attention_sim.paths.dsa import execute as dsa_execute
from attention_sim.paths.dsa import prefill_indexer_resource as dsa_prefill_indexer
from attention_sim.paths.mla import worker_bf16 as worker_mla
from attention_sim.paths.mla import worker_expanded as worker_mla_expanded
from attention_sim.problem import Problem
from harness.validation import dsa_resource, recurrent_panel
from harness.validation import m7_parameters as mp
from harness.validation.panels import (
    WORKERS,
    load,
    m7,
    resource_campaign,
    snapshot,
    validator,
)

# Field selection is explicit. Numeric coordinates, counters and schedules never become coefficients.
FIELDS = {
    **mp.FIELDS,
    "gemm_projection": "parameters",
    "v4_projection": "services",
    "steady": "online_exposed_us",
    "prefill": "first steady phases",
    "hardware": "memory launch_us first_ready_extra_us routes.prefill.phases_us routes.decode.phases_us routes.prefill.compound routes.decode.compound",
    "pipeline": "anchors",
    "v41_resources": "parameters",
    "waves": "services.decode_wide_pipe services.decode_wide_stats",
    "dsa": "services",
    "worker_paged": "shell_us update_us cache",
    "worker_paged_fp8": "shell_us update_us cache q_quant_us memory_service_scale",
    "worker_mla": "main merge update_us",
    "worker_mla_expanded": "services gemm_grid",
    "dsa_indexer": "scan selection",
    "dsa_prefill_indexer": "traffic gather scan topk",
    "recurrent_resource": "tiles miss_us",
    "recurrent_cache": "hot_fraction deferred_fraction",
    "recurrent_warp": "sm_issue_us",
    "chunk_resource": "kda gdn aux",
    "gdn_packed": "stages.conv",
    "delta_module_resource": "kda gdn",
    "speculative_resource": "kda gdn",
}
WORKER_MODELS = {
    "worker_paged": worker_paged,
    "worker_paged_fp8": worker_paged_fp8,
    "worker_mla": worker_mla,
    "worker_mla_expanded": worker_mla_expanded,
    "dsa_indexer": dsa_indexer,
    "dsa_prefill_indexer": dsa_prefill_indexer,
}
WORKER_FILES = {
    "worker_paged": "worker_paged_decode",
    "worker_paged_fp8": "worker_paged_decode_fp8",
    "worker_mla": "worker_mla_decode",
    "worker_mla_expanded": "worker_mla_expanded",
    "dsa_indexer": "dsa_indexer_resource",
    "dsa_prefill_indexer": "dsa_prefill_indexer_resource",
}


class Table(dict):
    def __getitem__(self, key):
        value = super().__getitem__(key)
        if key in self.cells:
            self.reads.add(self.cells[key])
        return value

    def get(self, key, default=None):
        return self[key] if key in self else default

    def items(self):
        return ((k, self[k]) for k in self)

    def values(self):
        return (self[k] for k in self)


class Vector(list):
    def __getitem__(self, key):
        if isinstance(key, slice):
            return [self[i] for i in range(*key.indices(len(self)))]
        if key < 0:
            key += len(self)
        if key in self.cells:
            self.reads.add(self.cells[key])
        return super().__getitem__(key)

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class Inputs:
    def __init__(self):
        self.cells = {}
        self.reads = set()
        self.ids = {}

    def copy(self, name, source, *, omit=(), fields=None):
        self.ids[name] = source["id"]

        def clone(obj):
            if not isinstance(obj, (list, dict)):
                return obj
            out = (
                Table({k: clone(v) for k, v in obj.items()})
                if isinstance(obj, dict)
                else Vector(map(clone, obj))
            )
            out.reads = self.reads
            out.cells = {}
            return out

        result = clone(source)
        fields = (
            (fields or FIELDS[name]).split()
            if name != "page"
            else ["cells." + k + ".steady_per_tile" for k in result["cells"]]
        )
        for field in fields:
            if field in omit:
                continue
            *parents, leaf = field.split(".")
            branch = result
            for key in parents:
                branch = branch[key]
            for path, obj, key in mp.leaves(branch, leaf, name + "." + field):
                obj.cells[key] = path
                self.cells[path] = (obj, key)
        return result


def durations(x):
    """Only modeled times, excluding comparison estimates, counts and fitted inputs."""
    if isinstance(x, list):
        for item in x:
            yield from durations(item)
    elif isinstance(x, dict):
        for k, v in x.items():
            if k in ("service_us", "stages_us", "boundary_us", "resource_bounds_us", "core_services"):
                yield from (a for a in v.values() if type(a) in (int, float))
            elif k in ("steps", "stages"):
                yield from durations(v)
            elif k in ("duration_us", "core_us", "latency_us", "main_us", "merge_us", "attention_us"):
                yield v


def clear_gemm():
    mp.v4.linear_core.cache_clear()
    delta_projection.projection.cache_clear()


def measure(inputs, run, expected=None):
    clear_gemm()
    inputs.reads.clear()
    result = run()
    base = result["latency_us"]
    if expected is not None and not isclose(base, expected, rel_tol=1e-12):
        raise ValueError(f"baseline changed: {base} vs {expected}")
    timings = tuple(durations(result))
    reads = sorted(inputs.reads)
    service, critical = [], []
    for path in reads:
        obj, key = inputs.cells[path]
        original = obj[key]
        try:
            obj[key] = original * 1.0001
            if path.startswith("gemm_"):
                clear_gemm()
            changed = run()
            if not isclose(base, changed["latency_us"], rel_tol=1e-12, abs_tol=1e-12):
                critical.append(path)
                service.append(path)
            elif any(
                not isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                for a, b in zip(timings, durations(changed), strict=True)
            ):
                service.append(path)
        finally:
            obj[key] = original
            if path.startswith("gemm_"):
                clear_gemm()
    return dict(
        latency_us=base,
        read=len(reads),
        service=len(service),
        critical=len(critical),
        read_fields=reads,
        service_fields=service,
        latency_fields=critical,
        by_source=dict(Counter(k.split(".")[0] for k in service)),
    )


def track_waves(inputs, stack):
    for attr, label in (("runtime_profile", "waves"), ("page_profile", "page")):
        private = inputs.copy(label, getattr(worker_paged, attr)())
        stack.enter_context(patch.object(worker_paged, attr, return_value=private))


def worker_jobs(name, hw, inputs, stack):
    panel = validator(WORKERS[name][0])
    model = WORKER_MODELS[name]
    path = snapshot(name)
    frozen = load(path.with_name(path.name.replace("score", "frozen")))
    p = read_profile(WORKER_FILES[name] + ".json") if name in WORKER_FILES else frozen["profiles"]["fp8"]
    candidate = frozen.get("profile") or frozen["profiles"]["fp8"]
    for field in FIELDS[name].split():
        if candidate[field] != p[field]:
            raise ValueError(f"{name}.{field} calibration changed after freeze")
    if "dispatch" in p and any(
        p["dispatch"].get(str(r["b"])) != candidate["dispatch"][str(r["b"])] for r in frozen["rows"]
    ):
        raise ValueError(f"{name} dispatch differs from forecast")
    p = inputs.copy(name, p)
    if name.startswith("worker_paged"):
        track_waves(inputs, stack)
    groups = {}
    for r in frozen["rows"]:
        if name.endswith("fp8") and r["cache"] != "fp8":
            continue
        if name == "dsa_prefill_indexer" and (
            r["cohort"] != "validation" or r["resource"]["route"]["indexer"] == "skipped"
        ):
            continue
        if name == "dsa_indexer":
            route = r["resource"]["route"]["topk_kernel"]
        elif name == "worker_mla_expanded":
            route = r["phase"]
        elif name.startswith("worker_paged"):
            route = p["dispatch"][str(r["b"])]["mode"]
        else:
            route = "indexer" if name.startswith("dsa") else "core"
        groups.setdefault(route, []).append(r)
    for route, rows in groups.items():
        r = rows[len(rows) // 2]
        if name.startswith("dsa"):
            spec = panel.spec(*r["shape"], *([r["budget"]] if "budget" in r else []))
            yield route, r["shape"], r["resource"]["latency_us"], partial(model.predict, spec, hw, p)
            continue
        b, k = r["b"], r["p"] + 1
        pred = frozen["predictions"][r["id"]]
        if name == "worker_paged_fp8":
            spec = panel.case_spec("fp8", b, k)
        elif name == "worker_mla_expanded":
            spec = panel.spec(b, r["q"], r["p"])
            for boundary, t in pred["resource"]["boundary_us"].items():
                if boundary in ("forward_mha", "core"):
                    yield (
                        route + "/" + boundary,
                        r["id"],
                        t,
                        partial(model.predict, dict(spec, boundary=boundary), hw, p),
                    )
            continue
        else:
            spec = panel.spec(b, k)
        yield route, r["id"], pred.get("core", pred)["latency_us"], partial(model.predict, spec, hw, p)


def delta_jobs(name, hw, inputs, stack, *, full=False):
    modules = {"recurrent": recurrent, "rm20": chunk, "rm21": delta_module, "speculative": speculative}
    files = ["recurrent_resource", "recurrent_cache", "recurrent_warp"] if name != "rm20" else []
    if name != "recurrent":
        files += ["chunk_resource", "gdn_packed"]
    if name in ("rm21", "speculative"):
        files += ["delta_module_resource"]
        gemm = inputs.copy("gemm_projection" if "parameters" in delta_projection.hardware("b200") else "gemm_bf16", delta_projection.hardware("b200"))
        for mod in (delta_projection, delta_module, speculative):
            stack.enter_context(patch.object(mod, "hardware", return_value=gemm))
    if name == "speculative":
        files += ["speculative_resource"]
    profiles = {k + ".json": inputs.copy(k, read_profile(k + ".json")) for k in files}
    for mod in modules.values():
        stack.enter_context(patch.object(mod, "read_profile", profiles.__getitem__))
    phases = {
        "recurrent": ["decode"],
        "rm20": ["prefill", "chunk"],
        "rm21": ["decode", "prefill", "chunk"],
        "speculative": ["speculative"],
    }
    if full:
        for f in ("kda", "gdn"):
            for phase in phases[name]:
                panel = json.loads((m7.REPORTS / name / "score.json").read_text())["worker"]
                rows = panel[f if phase == "speculative" else f + "_" + phase]["rows"]
                if phase != "speculative":
                    import gzip
                    with gzip.open(m7.RAW / "projections" / f"new_{f}_{phase}.json.gz") as source:
                        rows += json.load(source)["rows"]
                # Keep the same example as the previous audit, then cover the whole panel.
                example = {"decode": (16,96,1), "prefill": (4,0,128),
                           "chunk": (4,512,128), "speculative": (16,128,4)}[phase]
                for row in sorted(rows, key=lambda r: (r["b"],r["p"],r["q"]) != example):
                    b,p,q = (row[k] for k in "bpq")
                    fields = dict(draft_tokens=q-1) if phase == "speculative" else {}
                    spec = dict(family=f, phase=phase, execution="vllm_worker", **fields,
                                requests=[dict(id=str(i), query_tokens=q, past_tokens=p) for i in range(b)])
                    for boundary in (("core","module") if phase == "speculative" else ("module",)):
                        yield (f + "_" + phase + "/" + boundary, [b,p,q], None,
                               partial(modules[name].predict, dict(spec, boundary=boundary), hw))
        return
    for f, h in (("kda", 96), ("gdn", 32)):
        for phase in phases[name]:
            b, p, q = {
                "decode": (16, 96, 1),
                "prefill": (4, 0, 128),
                "chunk": (4, 512, 128),
                "speculative": (16, 128, 4),
            }[phase]
            spec = dict(
                family=f,
                execution="vllm_worker",
                phase=phase,
                requests=[dict(id=str(i), query_tokens=q, past_tokens=p) for i in range(b)],
            )
            if name == "recurrent":
                spec = recurrent_panel.spec(f, h, b, "worker")
            if name == "rm20":
                spec["heads"] = h
            if name == "speculative":
                spec["draft_tokens"] = q - 1
            for boundary in (
                ["core", "module"] if name == "speculative" else ["module" if name == "rm21" else "core"]
            ):
                yield (
                    f + "_" + phase + "/" + boundary,
                    [b, p, q],
                    None,
                    partial(modules[name].predict, dict(spec, boundary=boundary), hw),
                )


def v4_jobs(name, hw, inputs, stack):
    panel = m7.PANELS[name]
    frozen = m7.read(m7.REPORTS / name / "frozen.json")
    p, deps, sources = mp.inputs(name, panel.model, hw, frozen)
    p = inputs.copy(name, p)
    for key, value in deps.items():
        label = next((k for k, v in sources.items() if v is value), None)
        if label:
            deps[key] = inputs.copy(label, value)
    if name == "v4_worker_module":
        gemms = {k: inputs.copy("gemm_" + k, mp.v4.gemm_profile(k)) for k in ("bf16", "fp8_block")}
        stack.enter_context(patch.object(mp.v4, "gemm_profile", gemms.__getitem__))
    seen = set()
    for route, i, t, run in mp.cases(name, panel, frozen, hw, p, deps):
        if route not in seen:
            yield route, i, t, run
            seen.add(route)


def jobs(name, hw, inputs, stack):
    if name in WORKERS:
        yield from worker_jobs(name, hw, inputs, stack)
    elif name in m7.PANELS:
        yield from v4_jobs(name, hw, inputs, stack)
    elif name == "dense":
        rows = load(m7.REPORTS / "predictions_ready.json")["rows"]
        for route in ("prefill", "decode"):
            r = next(r for r in rows if r["route"] == route and r["cache"] == "evicted")
            problem = Problem.parse(dict(resource_campaign.from_shape(r["shape"]), cache="cold"))
            yield route, r["shape"], r["predicted_us"], partial(dense.predict_dense, problem, hw)
    elif name == "dsa":
        p = inputs.copy(name, dsa_execute.load_sparse_profile(hw))
        controls = load(snapshot(name).with_name("frozen.json"))["controls"]
        current = load(m7.RAW / "closure/warp_replay.json")["controls"] if hw.get("warp_locality") else None
        for key in ("k-129", "layout-73-1456-private-shuffled"):
            case = controls[key]
            rows = dsa_resource.control_ids(case)

            def run(rows=rows, warm=not case["cold"]):
                result = dsa_execute.execute_sparse(rows, hw, p, warm=warm)
                return dict(result, latency_us=result["attention_us"])

            # The raw intervention isolates the fused kernel. Add the same
            # logical-to-physical mapping as predict_sparse for the full boundary.
            def prepared(run=run, rows=rows):
                result = run()
                services = p["services"]
                mapping = services["map_one_us"] + (len(rows) - 1) / services["map_rows_per_us"]
                return dict(result, latency_us=mapping + result["attention_us"])

            expected = current[key] if current is not None else case["predictions"]["stage_candidate"]
            if not isclose(run()["latency_us"], expected, rel_tol=1e-12):
                raise ValueError("fused DSA prediction drift")
            yield key, key, None, prepared
    else:
        yield from delta_jobs(name, hw, inputs, stack)


def category(name, path):
    source = path.split(".")[0]
    if source == "v41_resources":
        return "shared_service" if ".rates." in path or ".graph." in path else "local"
    if source.startswith("gemm_"):
        return "external_gemm"
    if source in ("steady", "prefill"):
        return "compound"
    if source == "hardware":
        if ".compound." in path:
            return "compound"
        return "shared_service"
    if source in ("page", "waves", "pipeline"):
        return "compound"
    if path.startswith("worker_mla_expanded.gemm_grid."):
        return "projection_grid"
    owner = {
        "recurrent": "recurrent_resource",
        "rm20": "chunk_resource",
        "rm21": "delta_module_resource",
        "speculative": "speculative_resource",
    }.get(name, name)
    return "local" if owner == source else "reused"


def live_jobs(name, hw, inputs, stack):
    """Measure current worker and projection paths using public dispatch."""
    from attention_sim import Options, predict
    from attention_sim.paths.dense import paged_fp8 as worker_paged_fp8
    from attention_sim.paths.mla import worker_expanded as worker_mla_expanded
    from harness.validation import worker_mla_expanded as mla_panel
    from harness.validation.worker_paged_fp8 import case_spec

    def public(spec):
        expected = predict(spec, options=Options(model="resource"))
        if expected["status"] != "estimated":
            raise ValueError(f"unavailable release path: {spec}")
        return expected["latency_us"]

    if name in ("rm21", "speculative"):
        yield from delta_jobs(name, hw, inputs, stack, full=True)
    elif name == "v4_worker_module":
        from attention_sim.paths.deepseek_v4 import worker_module as v4
        deps = v4.resources(hw)
        for key, label in (("gemm","gemm_projection"), ("decode","v4_decode"),
                           ("compression","v4_compressor"), ("csa","v4_csa"), ("indexer","v4_csa_indexer")):
            deps[key] = inputs.copy(label, deps[key])
        p = inputs.copy("v4_projection", read_profile(v4.PROFILE))
        from harness.validation.mla_eval import verified
        cases = m7.read(m7.REPORTS / name / "frozen.json")["cases"]
        for i, row in enumerate(cases + verified(m7.RAW / "projections/v4.json")["rows"]):
            key, past = row["variant"], tuple(row["past"])
            spec = dict(family="deepseek_v4", variant=key, boundary="module", execution="vllm_worker",
                        requests=[dict(id=str(i), past_tokens=n) for i,n in enumerate(past)])
            yield key, i, public(spec), partial(v4.estimate, key, past, hw, p, deps)
    elif name == "dense":
        hw["prefill"] = inputs.copy("prefill",read_profile("dense_prefill.json"))
        hw["steady"] = inputs.copy("steady", read_profile("dense_steady.json"))
        for route, shape in (
            ("prefill", [1, 32, 1, 209, 0]),
            ("prefill_multiwave", [1, 32, 8, 2048, 0]),
            ("decode", [1, 32, 1, 1, 832]),
            ("decode_long", [1, 32, 1, 1, 25086]),
        ):
            spec = dict(resource_campaign.from_shape(shape), cache="cold")
            yield route, shape, public(spec), partial(dense.predict_dense, Problem.parse(spec), hw)
    elif name == "dsa":
        hw["warp_locality"] = True
        yield from jobs(name, hw, inputs, stack)
    elif name in ("worker_paged", "worker_paged_fp8"):
        fp8 = name == "worker_paged_fp8"
        model = worker_paged_fp8 if fp8 else worker_paged
        p = inputs.copy(name, model.load_worker_profile(hw), omit=("memory_service_scale",))
        if fp8:
            p["memory_service_scale"] = 1.0
        p["pipeline"] = inputs.copy("pipeline", read_profile(worker_paged.PIPELINE))["anchors"]
        cases = ((1, 2075), (8, 43), (16, 2075), (4, 4096)) if fp8 else ((1, 2069), (8, 37), (16, 2069))
        for b, k in cases:
            spec = case_spec("fp8" if fp8 else "bf16", b, k)
            route = p["dispatch"][str(b)]["mode"]
            key = f"{route}/b{b}" if fp8 else route
            yield key, [b, k], public(spec), partial(model.predict, spec, hw, p)
    elif name == "v41_module":
        from attention_sim.paths.deepseek_v41 import resources
        from harness.calibration.v41_worker_module import spec
        from harness.validation.v41_resources import inputs as module_inputs
        p = inputs.copy("v41_resources", resources.load(hw))
        for i,row in enumerate(module_inputs()["panels"]["primary"]["rows"]):
            for role in row["roles"]:
                req=spec(role,row["past"])
                d,mode,_=resources.layer.parse(req,p["graph_batches"])
                yield resources.layer.route(d,mode),i,public(req),partial(resources.predict,req,hw,profile=p)
    elif name == "v41_replay":
        panel = m7.PANELS[name]
        p = inputs.copy(name, read_profile(panel.model.PROFILE))
        frozen = m7.read(m7.REPORTS / name / "frozen.json")
        for route, i, _, run in mp.cases(name, panel, frozen, hw, p, {}):
            row = frozen["rows"][i]
            yield route, i, public(panel.spec(row["lengths"], row["hit"])), run
    elif name in ("expanded_fp8", "worker_mla_expanded"):
        p = inputs.copy("worker_mla_expanded", worker_mla_expanded.release_profile(hw))
        for q, past in ((127, 0), (157, 2624)):
            for boundary in ("core", "forward_mha"):
                spec = dict(mla_panel.spec(4, q, past, boundary=boundary), kv_dtype="fp8_e4m3" if name == "expanded_fp8" else "bf16")
                route = "chunk" if past else "prefill"
                expected = public(spec)
                with (
                    patch.object(profile, "load_resource", return_value=hw),
                    patch.object(worker_mla_expanded, "release_profile", return_value=p),
                ):
                    yield (
                        f"{route}/{boundary}",
                        [4, q, past],
                        expected,
                        partial(predict, spec, options=Options(model="resource")),
                    )
    else:
        raise ValueError(f"no updated route for {name}")


def range_summary(rows):
    services = [x["service"] for _, x in rows]
    critical = [x["critical"] for _, x in rows]
    i, r = max(rows, key=lambda x: x[1]["service"])
    return dict(n=len(rows), minimum=min(services), median=median(services), maximum=max(services),
                latency_only_range=[min(critical), max(critical)],
                example_max=dict(row=i, fields=r["service_fields"]))


def audit(name, *, live=False):
    inputs = Inputs()
    hw = inputs.copy("hardware", profile.load_resource())
    with ExitStack() as stack:
        stack.callback(clear_gemm)
        routes = {}
        counts = defaultdict(list)
        selected = live_jobs if live else jobs
        for route, case, expected, run in selected(name, hw, inputs, stack):
            result = measure(inputs, run, expected)
            classes = Counter(category(name, k) for k in result["service_fields"])
            routes.setdefault(route, dict(case=case, by_category=dict(classes), **result))
            if live and name in ("v41_module", "v41_replay", "v4_worker_module", "rm21", "speculative"):
                counts[route].append((case, result))
    return dict(
        **({"all_cases": {k: range_summary(v) for k, v in counts.items()}} if counts else {}),
        profile_ids=inputs.ids,
        inventory=dict(Counter(k.split(".")[0] for k in inputs.cells)),
        examples=routes,
    )
