"""Read-only replay of the final resource panels. Never call a capture or fit on holdouts."""

import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from harness import resource_campaign
from harness.validation import dsa_resource, m7

RAW, REPORTS = m7.RAW, m7.REPORTS
WORKERS = {
    "worker_paged": ("worker_paged_decode", "confirmation_native confirmation_controlled"),
    "worker_paged_fp8": ("worker_paged_fp8", "native_fp8 native_bf16 controls writer_probe"),
    "worker_mla": ("worker_mla", "native controls"),
    "worker_mla_expanded": ("worker_mla_expanded", "native_first native_history controls"),
    "worker_mla_fp8": ("worker_mla_fp8", "native_fp8 native_bf16 controls"),
    "dsa_indexer": ("dsa_indexer_resource", "native controls"),
    "dsa_prefill_indexer": ("dsa_prefill_indexer_resource", "default workspace numeric"),
}
DELTA = dict(recurrent="recurrent", rm20="chunk_score", rm21="delta_module", speculative="speculative")


def load(path):
    return json.loads(path.read_text())


def validator(name):
    return import_module("harness.validation." + name)


def snapshot(name):
    if name == "dense":
        return REPORTS / "score_ready.json"
    folder = "dsa/stages" if name == "dsa" else name
    return REPORTS / folder / ("confirmation_score.json" if name == "worker_paged" else "score.json")


def replay(name):
    folder = snapshot(name).parent
    raw = RAW / folder.relative_to(REPORTS)
    if name == "dsa":
        return dsa_resource.score(
            folder / "frozen.json", raw / "native.json", raw / "controlled.json", raw / "cache_pairs.json"
        )
    if name in DELTA:
        return validator(DELTA[name]).score()
    if name == "m7":
        return m7.evaluate()
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "score.json"
        if name == "dense":
            resource_campaign.score(
                folder / "predictions_ready.json",
                raw / "holdout_ready.json",
                out,
                raw / "counters_ready.json",
            )
        else:
            module, files = WORKERS[name]
            frozen = "confirmation_frozen.json" if name == "worker_paged" else "frozen.json"
            validator(module).score(folder / frozen, *(raw / (file + ".json") for file in files.split()), out)
        return load(out)


def verify(label, actual, frozen):
    """JSON normalizes tuple/list and integer group keys before exact comparison."""
    from attention_sim.hardware.loader import digest

    if digest(json.loads(json.dumps(actual))) != digest(frozen):
        raise ValueError(f"replay differs from frozen evidence: {label}")
    return digest(frozen)


def dense_checks():
    from math import isclose

    from attention_sim.problem import Problem
    from attention_sim.paths.dense.fixed import predict_dense
    from attention_sim.hardware.resource import load_resource
    from harness import resource_profile as builder
    from harness.scoring import summary
    from harness.validation.resource_dense_fast import paired

    hw = load_resource()
    verify(
        "profile",
        builder.build(
            RAW / "probes.json", RAW / "inventory.json", RAW / "kv_bandwidth.csv", RAW / "kv_ready.csv"
        ),
        hw,
    )
    phases = builder.validate_probes(RAW / "probes.json", hw)
    transfer = builder.validate_transport(RAW / "kv_bandwidth_holdout.csv", RAW / "kv_ready_holdout.csv", hw)
    verify("probes", phases, load(REPORTS / "probes.json"))
    verify("transport", transfer, load(REPORTS / "transport_probes.json"))
    probes = (
        {k: phases[k] for k in ("compounds", "isolated")}
        | phases["by_probe"]
        | {k: transfer[k] for k in ("bandwidth", "readiness")}
    )
    rows = load(REPORTS / "predictions_ready.json")["rows"]
    measured = {(tuple(r["shape"]), r["cache"]): r for r in load(RAW / "holdout_ready.json")["rows"]}
    split = {}
    checked = 0
    for r in rows:
        shape = r["shape"]
        spec = resource_campaign.from_shape(shape)
        spec["cache"] = "cold" if r["cache"] == "evicted" else "warm"
        # Replay the original profile without the separately frozen steady-state probe.
        result = predict_dense(Problem.parse(spec), hw)
        actual = measured[tuple(shape), r["cache"]]
        if (
            not actual["verified"]
            or not isclose(result["latency_us"], r["predicted_us"], rel_tol=1e-12)
            or result["traffic"] != r["traffic"]
        ):
            raise ValueError(f"dense correctness, traffic or prediction drift at {shape}")
        if r["cache"] == "warm":
            heads = "MQA" if shape[2] == 1 else "MHA" if shape[2] == shape[1] else "GQA"
            split.setdefault(r["route"] + "/" + heads, []).append(dict(r, actual_us=actual["us"]))
            for cache in ("warm", "cold"):
                paired(dict(spec, cache=cache), trace=True)
                checked += 1
    if checked != m7.read(REPORTS / "dense_exact_fast.json")["dense_holdout_cache_configurations"]:
        raise ValueError("incomplete exact_fast coverage")
    return probes, dict(
        forecasts=len(rows), exact_fast=checked, by_heads={k: summary(v) for k, v in split.items()}
    )


def evaluate():
    scores = {}
    hashes = {}
    for name in ("dense", "dsa", *WORKERS, *DELTA, "m7"):
        scores[name] = replay(name)
        hashes[name] = verify(name, scores[name], load(snapshot(name)))
    for name in m7.PANELS:
        hashes[name] = scores["m7"]["panels"][name]["score_id"]
    probes, checks = dense_checks()
    return scores, hashes, probes, checks


def evidence(scores):
    from harness.validation import design_acceptance
    from harness.validation import worker_mla_cache_trace as trace

    historical = design_acceptance.report()
    verify("legacy", historical, load(m7.ROOT / "reports/design_acceptance.json"))
    base = RAW / "worker_mla_fp8/cache_trace"
    counts = trace.counter_evidence(base / "counters.csv", base / "counter_markers.txt", fp8=True)
    verify("cache counter", counts, m7.read(base / "counters.json"))
    diagnosis = trace.summarize(
        m7.read(base / "timing.json"),
        counts,
        m7.read(REPORTS / "worker_mla_fp8/frozen.json"),
        m7.read(base / "no_pdl.json"),
    )
    verify("cache trace", diagnosis, m7.read(REPORTS / "worker_mla_fp8/cache_trace/report.json"))
    return dict(
        legacy_groups_excluded=historical["groups"],
        mla_fp8_recalibration=diagnosis["supports_recalibration"],
        mla_fp8_cache_trace=diagnosis["id"],
        dsa_indexer_skips=scores["dsa_prefill_indexer"]["checked_skips"],
        m7_state=scores["m7"]["state"],
        unsupported=scores["m7"]["unsupported"],
        recurrent_padding=scores["recurrent"]["padding_checks"],
        rm20_state=scores["rm20"]["state"],
        speculative_state=scores["speculative"]["state"],
        rm21_scope=scores["rm21"]["acceptance_scope"],
    )


def supplemental():
    """Fresh graph-only B200 worker data, disjoint from the original 24 lengths and batches."""
    from statistics import median

    from attention_sim.hardware.resource import load_resource
    from harness.scoring import summary
    from harness.validation import worker_paged_fp8 as panel

    path = RAW / "audit"
    lock = m7.read(path / "frozen.json")
    raw = m7.read(path / "native.json")
    base = m7.read(REPORTS / "worker_paged_fp8/frozen.json")
    if lock["base"] != base["id"] or raw["forecast_id"] != lock["id"] or raw["precision"] != "fp8":
        raise ValueError("supplemental panel provenance mismatch")
    old = {(r["b"], r["p"]) for r in base["rows"]}
    cases = lock["rows"]
    fresh = {(r["b"], r["p"]) for r in cases}
    if old & fresh or len(fresh) != 24 or len(cases) != 24:
        raise ValueError("supplemental panel coverage mismatch")
    if any(
        (r["vllm"], r["graph_mode"], r["audit_fast_start"]) != ("0.32.0", "FULL_AND_PIECEWISE", False)
        for r in raw["rows"]
    ):
        raise ValueError("unexpected worker protocol")
    hw = load_resource()
    profiles = base["profiles"]
    baseline = profiles["fp8"]
    shell = profiles["bf16"]["shell_us"]
    variants = dict(
        baseline={},
        shared_shell_us=dict(shell_us=shell),
        unit_memory_scale=dict(memory_service_scale=1.0),
        shared_and_unit=dict(shell_us=shell, memory_service_scale=1.0),
    )
    forecasts = {}
    timings = {}
    for r in cases:
        b, k = r["b"], r["p"] + 1
        spec = panel.case_spec("fp8", b, k)
        models = {key: panel.fp8.predict(spec, hw, baseline | v) for key, v in variants.items()}
        timings[r["id"]] = {key: v["latency_us"] for key, v in models.items()}
        forecasts[r["id"]] = dict(
            core=models["baseline"],
            kv_update=panel.fp8.predict(dict(spec, boundary="kv_update"), hw, baseline),
        )
    verify("frozen supplemental predictions", timings, lock["predictions"])
    rows = panel.observed_rows(dict(base, rows=cases, predictions=forecasts), [raw])
    groups = {}
    pairs = []
    for axis, other in (("b", "p"), ("p", "b")):
        for val in sorted({r[other] for r in cases}):
            ids = [r["id"] for r in sorted(cases, key=lambda r: r[axis]) if r[other] == val]
            for a, b in zip(ids, ids[1:], strict=False):
                pairs.append(
                    panel.compare(rows[a]["core_us"], rows[b]["core_us"], timings[a], timings[b], worker=True)
                )
    observed = m7.read(RAW / "worker_paged_fp8/controls.json")
    for tag, change in variants.items():
        controls = {}
        for b, k in [*base["cache_cases"], *(pair for edge in base["page_edges"] for pair in edge)]:
            controls[f"b{b}-k{k}"] = {
                state: panel.fp8.predict(panel.case_spec("fp8", b, k, state=state), hw, baseline | change)
                for state in panel.bf16.CACHE_STATES
            }
        _, contrasts = panel.controlled_pairs(dict(base, controls=controls), observed)
        groups[tag] = dict(
            **summary(
                [
                    dict(case=k, actual_us=median(row["core_us"]), predicted_us=timings[k][tag])
                    for k, row in rows.items()
                ]
            ),
            shape_direction=panel.direction_summary(pairs, tag),
            prior_cache_direction=panel.direction_summary(
                [r for r in contrasts if r["kind"] == "cache"], "resource"
            ),
            prior_page_direction=panel.direction_summary(
                [r for r in contrasts if r["kind"] == "page_edge"], "resource"
            ),
        )
    return dict(forecast=lock["id"], native=raw["id"], groups=groups)
