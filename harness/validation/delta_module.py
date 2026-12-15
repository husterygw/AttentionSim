"""Verify RM21 TP1 physical boundaries, compare paired Worker timelines and audit costs."""

import gzip
import json
from math import isfinite
from statistics import median

from attention_sim import Options, predict
from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.delta.projection import WEIGHTS, projection
from harness.calibration.delta_module import PROFILE, RAW, build, duration
from harness.validation.dsa_resource import percentiles
from harness.validation.evidence import forecast_digest
from harness.validation.worker_paged_decode import compare, direction_summary

MM = ("nvjet_", "void cutlass::Kernel")


def panel(phase):
    if phase == "decode":
        return [(b, 96, 1) for b in range(1, 65)]
    common = (3, 15, 16, 17, 33, 63, 64, 65, 88, 120, 128, 136, 264, 504, 512, 520, 704, 960, 1024)
    single = (
        2,
        5,
        7,
        8,
        9,
        14,
        18,
        31,
        32,
        34,
        47,
        48,
        49,
        62,
        66,
        96,
        127,
        129,
        255,
        256,
        257,
        511,
        513,
        768,
        1025,
        1536,
        2048,
        3072,
        4096,
        6144,
    )
    return [
        (b, 512 if phase == "chunk" else 0, q)
        for b in range(1, 9)
        for q in sorted(common + (single if b == 1 else ()))
    ]


def prediction(f, phase, b, p, q, target="b200", trace=False):
    spec = dict(
        family=f,
        phase=phase,
        boundary="module",
        execution="vllm_worker",
        target_spec=target,
        requests=[dict(id=str(i), past_tokens=p, query_tokens=q) for i in range(b)],
    )
    y = predict(spec, options=Options(model="resource", trace=trace))
    if y["status"] not in ("estimated", "scenario"):
        raise ValueError(y)
    return y


def forecast(f, phase, *, expected=None):
    return forecast_digest([(s, prediction(f, phase, *s)) for s in panel(phase)], expected)


def expected_events(f, step, core):
    # Each item is a kernel signature and optional exact launch grid.
    single = step["tokens"] == 1
    yield MM, None
    yield MM, None
    if f == "kda":
        if not single:
            for _ in range(3):
                yield "_causal_conv1d_fwd", None
            yield "_gather_initial_states", None
            yield "direct_copy_kernel", None
    else:
        yield "triton_poi_fused_", None
        yield "triton_poi_fused_zeros_", None
        yield "_causal_conv1d_update" if single else "_causal_conv1d_fwd", None
        if not single:
            for k in (
                "_fused_post_conv",
                "direct_copy_kernel",
                ("index_kernel", "vectorized_gather"),
                "bitwise_not",
                "masked_fill",
                "direct_copy_kernel",
                "exp_kernel",
            ):
                yield k, None
    if "geometry" in core:
        yield core["backend"], core["geometry"]["grid"]
    else:
        from harness.validation.chunk_score import LAUNCHES

        names = dict(
            prepare="_flash_kda_fwd_prepare",
            propagate="_flash_kda_fwd_recurrence",
            ut="CPDeltaRuleTPrecompute",
            transfer="CPDeltaRuleMNPrecompute",
            fixup="CPDeltaRuleFixup",
            readout="CPDeltaRulePrefill",
            chunked="GatedDeltaNetChunkedKernel",
            packed="packed_decode_kernel",
        )
        for e in core["stages"]:
            key = e["stage"]
            if key not in LAUNCHES:
                raise ValueError("unexpected core stage")
            yield names[key], e["grid"]
    if step["checkpoint_offset"]:
        yield "store_cache_checkpoints_kernel", None
    if not single:
        yield "direct_copy_kernel", None
        yield "index_put_kernel", None
        if f == "gdn":
            yield "Memcpy DtoD", None
    if f == "gdn":
        yield "rsqrt_silu", [step["m"] * 4, 1, 1]
    elif not single:
        yield "layer_norm_gated_fwd_kernel", [step["m"] * 6, 1, 1]
    yield MM, None


def verify(sample, y):
    span = busy = 0.0
    signature = []
    projections = dict.fromkeys(WEIGHTS[y["family"]], 0.0)
    for i, (actual, step) in enumerate(zip(sample, y["steps"], strict=True)):
        mode = step["mode"]
        if (actual["mode"], actual["tokens"], actual["m"], actual["graphs"]) != (
            mode,
            step["tokens"],
            step["m"],
            {"NONE": 0, "PIECEWISE": 2, "FULL": 1}[mode],
        ):
            raise ValueError(
                f"unexpected step mode or padding {actual['tokens'], actual['mode'], actual['m'], actual['graphs']}"
            )
        events = actual["events"]
        if not events or len({e["stream"] for e in events}) != 1 or events[0]["start"] != 0:
            raise ValueError("unmodeled stream dependency")
        core = y["core"] if y["phase"] == "decode" else y["core"]["steps"][i]
        work = []
        end = 0.0
        roles = iter(projections)
        current = None
        for e in events:
            name = e["name"]
            if "splitKreduce" in name:
                if not work or not work[-1]["name"].startswith(MM):
                    raise ValueError("unexpected reducer")
            else:
                work.append(e)
                current = next(roles, None) if name.startswith(MM) else None
            if current:
                projections[current] += e["us"]
            start = e["start"]
            if not isfinite(start) or start < 0 or not isfinite(e["us"]) or e["us"] <= 0:
                raise ValueError("invalid kernel timing")
            busy += max(0, start + e["us"] - max(start, end))
            end = max(end, start + e["us"])
            signature.append((name, e.get("grid"), e.get("block")))
        span += end
        for (key, grid), e in zip(expected_events(y["family"], step, core), work, strict=True):
            allowed = (key,) if isinstance(key, str) else key
            if not any(k in e["name"] for k in allowed) or (grid and e.get("grid") != grid):
                raise ValueError(f"expected {key} {grid}, got {e['name']} {e.get('grid')}")
    return span, busy, digest(signature), projections


def worker_row(f, phase, row):
    b, p, q = [row[k] for k in "bpq"]
    y = prediction(f, phase, b, p, q, trace=True)
    if y["state_versions"] != {str(i): p + q for i in range(b)}:
        raise ValueError("wrong final version")
    if len(row["samples"]) != 5 or len(row["control"]) != (0 if phase == "decode" else 5):
        raise ValueError("missing module samples")
    times = [verify(s, y) for s in row["samples"]]
    control = [verify(s, y) for s in row["control"]] or times
    if len({item[2] for item in times + control}) != 1:
        raise ValueError("queued and natural worker dispatch differ")
    samples = [item[0] for item in times]
    observed = median(samples)
    service = {}
    for s in y["steps"]:
        for key, us in s["service_us"].items():
            service[key] = service.get(key, 0) + us
    return dict(
        b=b,
        p=p,
        q=q,
        backend=y["steps"][0]["backend"],
        samples=samples,
        actual=observed,
        worker_span=median(v[0] for v in control),
        worker_busy=median(v[1] for v in control),
        gpu_busy=median(v[1] for v in times),
        resource=y["latency_us"],
        core_us=y["core_us"],
        stages=service,
        projection_busy_us={key: median(t[3][key] for t in control) for key in WEIGHTS[f]},
        worker_gap_us=median(t[0] - t[1] for t in control),
        parameters={k: len(v) for k, v in y["parameters"].items()},
        total_parameters=y["calibrated_parameters"],
    )


def errors(rows, ref="actual"):
    values = [100 * abs(row["resource"] / row[ref] - 1) for row in rows]
    stats = percentiles(values)
    return dict(n=len(rows), **stats, passed=stats["p50"] < 15 and stats["p90"] < 30)


def directions(rows):
    panel = {(r["b"], r["q"]): r for r in rows}
    pairs = []
    for (b, q), r in panel.items():
        for key, other in [("batch", (2 * b, q)), ("length", (b, q * 8))]:
            if other not in panel:
                continue
            t = panel[other]
            pair = compare(r["samples"], t["samples"], dict(module=r["resource"]), dict(module=t["resource"]))
            pairs.append(dict(axis=key, b=b, q=q, to=other, **pair))
    return dict(
        **direction_summary(pairs, "module"),
        pairs=pairs,
        by_axis={
            axis: direction_summary([r for r in pairs if r["axis"] == axis], "module")
            for axis in sorted({r["axis"] for r in pairs})
        },
    )


def audit(doc):
    f, phase = doc["family"], doc["phase"]
    meta = doc["meta"]
    (cache,) = meta["cache"].values()
    if (
        doc["vllm"] != "0.32.0"
        or doc["device"] != "b200"
        or doc["budget"] != 8192
        or meta["weights"] != [list(v) for v in WEIGHTS[f].values()]
        or meta["overlap"]
        or meta["fused_spec"]
        or cache["block_size"] != (16 if phase == "chunk" else 8192)
        or cache["dtype"] != "(torch.bfloat16, torch.float32)"
    ):
        raise ValueError("incompatible TP1 worker")
    if doc["forecast"] != forecast(f, phase, expected=doc["forecast"]):
        # Old observations carry a full pre-compression prediction digest.
        # Reconstruct that forecast before rescoring the same raw worker calls.
        from harness.validation.delta_reference import frozen
        with frozen():
            if doc["forecast"] != forecast(f, phase, expected=doc["forecast"]):
                raise ValueError("stale forecast")
    rows = []
    for case, row in zip(panel(phase), doc["rows"], strict=True):
        if tuple(row[k] for k in "bpq") != case:
            raise ValueError("worker shape changed")
        try:
            rows.append(worker_row(f, phase, row))
        except ValueError as err:
            raise ValueError(f"{f} {phase} {case}: {err}") from err
    groups = {
        key: errors([r for r in rows if r["backend"] == key]) for key in sorted({r["backend"] for r in rows})
    }
    counts = {
        k: [min(v), max(v)]
        for k in ("module", "shared", "gemm_selected", "total")
        for v in [[r["total_parameters"] if k == "total" else r["parameters"][k] for r in rows]]
    }
    return dict(
        timing=errors(rows),
        worker_busy=errors(rows, "worker_busy"),
        worker_span=errors(rows, "worker_span"),
        by_backend=groups,
        projection_busy={
            key: errors([dict(resource=r["stages"][key], actual=r["projection_busy_us"][key]) for r in rows])
            for key in WEIGHTS[f]
        },
        median_worker_gap_us=median(r["worker_gap_us"] for r in rows),
        directions=directions(rows),
        parameter_ranges=counts,
        forecast=doc["forecast"],
        rows=rows,
    )


def probe_report(root):
    doc = json.loads((root / "predecessor.json").read_text())
    report = {}
    for f in ("kda", "gdn"):
        rows = []
        for r in json.loads((root / f"{f}.json").read_text())["weights"]:
            m, n, k = [r[key] for key in "mnk"]
            info, _ = projection("b200", m, n, k)
            rows.append(
                dict(
                    m=m,
                    n=n,
                    k=k,
                    same_us=median(r["same"]),
                    rotating_us=median(r["rotating"]),
                    gemm_us=info["us"],
                )
            )
        state = [
            dict(m=r["m"], b=r["b"], hot_us=duration(r["hot"]), after_us=duration(r["after"]))
            for r in doc["states"]
            if r["family"] == f
        ]
        report[f] = dict(weights=rows, state=state)
    return report


def score(root=RAW):
    profile = build(root)
    if profile != read_profile(PROFILE):
        raise ValueError("stale RM21 calibration")
    report = dict(profile_id=profile["id"], probes=probe_report(root), worker={}, scenarios={})
    all_rows = []
    for f in ("kda", "gdn"):
        for phase in ("decode", "prefill", "chunk"):
            key = f + "_" + phase
            with gzip.open(root / f"confirm_{key}.json.gz") as file:
                doc = json.load(file)
            if (doc["family"], doc["phase"]) != (f, phase):
                raise ValueError("unexpected worker evidence")
            w = report["worker"][key] = audit(doc)
            all_rows.extend(w["rows"])
            b, p, q = {"decode": (16, 96, 1), "prefill": (1, 0, 1024), "chunk": (4, 512, 65)}[phase]
            report["scenarios"][key] = dict(
                b=b,
                p=p,
                q=q,
                latency_us={
                    target: prediction(f, phase, b, p, q, target)["latency_us"]
                    for target in ("b200", "b300", "dv100p", "dv105")
                },
            )
    report["gpu_span"] = errors(all_rows)
    report["worker_busy"] = errors(all_rows, "worker_busy")
    report["worker_span"] = errors(all_rows, "worker_span")
    report["directions"] = {
        key: sum(w["directions"][key] for w in report["worker"].values()) for key in ("correct", "decisive")
    }
    report["acceptance_scope"] = (
        "Prequeued GPU span (native FULL decode), natural GPU busy and intervention directions. Host submission gaps excluded."
    )
    report["passed"] = all(
        w["timing"]["passed"]
        and w["worker_busy"]["passed"]
        and w["directions"]["passed"]
        and all(v["passed"] for v in w["directions"]["by_axis"].values())
        and all(g["passed"] and g["n"] >= 24 for g in w["by_backend"].values())
        for w in report["worker"].values()
    )
    return report


def latency_passed(report):
    return all(w["timing"]["passed"] and w["worker_busy"]["passed"]
               and all(g["passed"] and g["n"] >= 24 for g in w["by_backend"].values())
               for w in report["worker"].values())


if __name__ == "__main__":
    import argparse

    from harness.native import persist

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out")
    options = cli.parse_args()
    report = score()
    if options.out:
        persist(options.out, report)
    for name, w in report["worker"].items():
        print(name, w["timing"], w["directions"]["by_axis"], w["parameter_ranges"])
    print(
        "GPU span",
        report["gpu_span"],
        "control busy",
        report["worker_busy"],
        "control span",
        report["worker_span"],
    )
    print("directions", report["directions"], "passed", report["passed"])
