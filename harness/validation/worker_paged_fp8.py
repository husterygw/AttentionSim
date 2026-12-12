"""Freeze and validate native B200 FP8 GQA with matched BF16 controls."""

import argparse
import csv
import gzip
import json
from itertools import product
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.dense import paged as bf16, paged_fp8 as fp8
from attention_sim.hardware.resource import load_resource
from harness.collect import worker_attention
from harness.native import persist, sha
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.evidence import matches_source
from harness.validation.worker_paged_decode import (
    ANCHORS, BATCHES, RAW, ROOT, compare, direction_summary, spec, topology,
)

CACHE_CASES = ((1, 1152), (4, 2584), (8, 3008), (16, 1504), (16, 6432))
PAGE_EDGES = (((16, 111), (16, 112), (16, 113)), ((4, 4607), (4, 4608), (4, 4609)))
VARIANTS = ("fp8", "bf16")


def case_spec(kind, batch, length, *, state="after_kv_write", pages=None, boundary="core"):
    intent = dict(spec(batch, length, state=state, pages=pages), boundary=boundary)
    if kind == "fp8":
        intent["kv_dtype"] = fp8.FORMAT
    return intent


def holdout(survey, primitive):
    used = {(r["b"], r["k"]) for r in survey} | {(r["batch"], r["length"]) for r in primitive["rows"]}
    used |= {(b, 1429) for b in BATCHES}
    for stem in ("holdout", "primitive", "followup_worker", "followup_primitives", "followup_alternate"):
        with gzip.open(RAW / f"{stem}.json.gz", "rt") as f:
            for r in json.load(f):
                case = r.get("case", {})
                if (case.get("kind"), case.get("phase"), case.get("kv_heads")) == ("dense", "decode", 8):
                    used.add((case["b"], case["p"] + 1))
    previous = ROOT / "reports/b200/resource/worker_paged"
    for name in ("frozen.json", "confirmation_frozen.json"):
        for r in verified(previous / name)["rows"]:
            used.add((r["b"], r["p"] + 1))
    catalog = {}
    with gzip.open(ROOT / "configs/suites/ops_simu.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if tuple(r[k] for k in ("phase", "B200", "q_heads", "kv_heads", "qk_dim", "query", "window",
                                    "attention_dtype", "kv_dtype")) == ("generation", "1", "32", "8", "128", "1", "0",
                                                                         "bfloat16", "fp8"):
                catalog[int(r["batch"]), int(r["past"]) + 1] = r["id"]
    rows = []
    for batch, anchor in product(BATCHES, ANCHORS):
        length = anchor + 27 if anchor < 8192 else anchor - 55
        if (batch, length) in used:
            raise ValueError(f"historical or calibration shape in FP8 holdout: {batch, length}")
        for precision in VARIANTS:
            rows.append(dict(id=f"{precision}-b{batch}-k{length}", kind="dense", phase="decode", b=batch, q=1,
                             p=length - 1, kv_heads=8, cache=precision, cohort=f"dense-8-{precision}-decode",
                             capture_decode_stages=True, anchor=anchor, catalog_id=catalog[batch, anchor]))
    return rows


def sources():
    return {"fp8": sha(Path(fp8.__file__)), "bf16": sha(Path(bf16.__file__))}


def freeze(candidate, survey, primitive, out):
    hardware = load_resource()
    profiles = {"fp8": fp8.load_worker_profile(hardware, candidate), "bf16": bf16.load_worker_profile(hardware)}
    models = {"fp8": fp8, "bf16": bf16}
    rows = holdout(json.loads(survey.read_text()), verified(primitive))
    predictions = {}
    for row in rows:
        kind, batch, length = row["cache"], row["b"], row["p"] + 1
        predictions[row["id"]] = {boundary: models[kind].predict(case_spec(kind, batch, length, boundary=boundary),
                                                                 hardware, profiles[kind])
                                  for boundary in ("core", "kv_update")}
        if any(p["status"] != "estimated" for p in predictions[row["id"]].values()):
            raise ValueError(f"unmatched forecast {row['id']}")
    controlled = {}
    for b, k in (*CACHE_CASES, *(case for triple in PAGE_EDGES for case in triple)):
        key = f"b{b}-k{k}"
        controlled[key] = {state: fp8.predict(case_spec("fp8", b, k, state=state), hardware, profiles["fp8"])
                           for state in bf16.CACHE_STATES}
    doc = dict(rows=rows, predictions=predictions, controls=controlled, cache_cases=CACHE_CASES, page_edges=PAGE_EDGES,
               profiles=profiles, source_sha256=sources(), hardware_id=hardware["id"])
    persist(out, dict(doc, id=digest(doc)))


def collect_native(lock, work, out, precision):
    f = verified(lock)
    rows = [r for r in f["rows"] if r["cache"] == precision]
    worker_attention.run(rows, work, 3, False, retry_errors=True, capture_pages=True)
    doc = dict(forecast_id=f["id"], precision=precision, rows=[json.loads((work / f"{r['id']}.json").read_text()) for r in rows])
    persist(out, dict(doc, id=digest(doc)))


def collect_controls(lock, out):
    from microbench.worker_paged_decode import Fixture, require_b200, timed_states, writer_timings

    f = verified(lock)
    meta = require_b200()
    measured = {}
    for b, k in (*f["cache_cases"], *(case for triple in f["page_edges"] for case in triple)):
        fixture = Fixture(b, k, fp8=True, eviction="read", seed=883)
        fixture.verify()
        stages, times = timed_states(fixture, balanced=True)
        measured[f"b{b}-k{k}"] = dict(stages=stages, times_us=times)
        print(b, k, {s: round(median(v), 3) for s, v in times.items()}, flush=True)
    writers = {}
    for b in BATCHES:
        fixture = Fixture(b, 1429, eviction="read", seed=883)
        writers[str(b)] = writer_timings(fixture)
    doc = dict(meta, forecast_id=f["id"], rows=measured, bf16_writer_controls=writers,
               eviction="read", sampling="balanced_same_graph")
    persist(out, dict(doc, id=digest(doc)))


def observed_rows(f, sources_data):
    hardware = load_resource()
    if not matches_source(f, sources()) or f["hardware_id"] != hardware["id"]:
        raise ValueError("resource model changed after freeze")
    results = {}
    for data in sources_data:
        kind = data["precision"]
        model = fp8 if kind == "fp8" else bf16
        cases = [r for r in f["rows"] if r["cache"] == kind]
        for case, measured in zip(cases, data["rows"], strict=True):
            name, b, length = case["id"], case["b"], case["p"] + 1
            if measured["case"] != case or measured.get("error"):
                raise ValueError(f"worker failed {name}: {measured.get('error')}")
            core = f["predictions"][name]["core"]
            core_us, writer_us, quant_us = [], [], []
            for pages, (step,) in zip(measured["decode_pages"], measured["samples"], strict=True):
                topology(step["core"]["timeline"], core)
                page_bytes = fp8.PAGE_BYTES if kind == "fp8" else bf16.PAGE_BYTES
                if (pages["lengths"] != [length] * b or pages["page_size"] != bf16.PAGE
                    or measured["page_size"] != bf16.PAGE or step["graph_launches"] != 1
                    or any(s["bytes_per_page"] != page_bytes for layer in measured["layer_cache_specs"] for s in layer.values())):
                    raise ValueError(f"worker page metadata differs from the frozen layout: {name}")
                replay = model.predict(case_spec(kind, b, length, pages=pages["rows"]), hardware, f["profiles"][kind])
                if replay["traffic"] != core["traffic"] or replay["latency_us"] != core["latency_us"]:
                    raise ValueError(f"worker page allocations differ from the freeze: {name}")
                core_us.append(step["core"]["busy_us"])
                writer = step["kv_update"]
                if writer:
                    writer_us.append(writer["busy_us"])
                quant = step.get("query_prepare")
                if quant:
                    quant_us.append(quant["busy_us"])
            if len(core_us) != 3:
                raise ValueError(f"expected three worker repeats: {name}")
            results[name] = dict(case=case, core_us=core_us, writer_us=writer_us, query_prepare_us=quant_us,
                                 predicted_us=core["latency_us"], **({"legacy_us": core["legacy_worker_us"]} if "legacy_worker_us" in core else {}),
                                 predicted_writer_us=f["predictions"][name]["kv_update"]["latency_us"],
                                 predicted_query_prepare_us=core.get("query_prepare_reference_us"))
    return results


def duration_stats(rows, forecast, observation):
    matched = [r for r in rows if r[observation] and r[forecast] is not None]
    if not matched:
        return dict(count=0)
    actual = [median(r[observation]) for r in matched]
    predicted = [r[forecast] for r in matched]
    return dict(count=len(matched), ape_pct=percentiles(ape(predicted, [r[observation] for r in matched])),
                absolute_us=percentiles([abs(p - a) for p, a in zip(predicted, actual, strict=True)]),
                bias_us=median(p - a for p, a in zip(predicted, actual, strict=True)))


def native_pairs(results):
    rows = [r for r in results.values() if r["case"]["cache"] == "fp8"]
    pairs = []

    def times(row):
        values = {"resource": row["predicted_us"]}
        if "legacy_us" in row:
            values["legacy"] = row["legacy_us"]
        return values

    def pair(kind, a, b):
        return dict(kind=kind, before=a["case"]["id"], after=b["case"]["id"], **compare(
            a["core_us"], b["core_us"], times(a), times(b), worker=True))

    for row in rows:
        peer = results["bf16-" + row["case"]["id"].removeprefix("fp8-")]
        pairs.append(pair("bf16_to_fp8", peer, row))
    for axis, grouped in (("b", "p"), ("p", "b")):
        for value in sorted({r["case"][grouped] for r in rows}):
            line = sorted((r for r in rows if r["case"][grouped] == value), key=lambda r: r["case"][axis])
            pairs.extend(pair("shape", a, b) for a, b in zip(line, line[1:]))
    return pairs


def controlled_pairs(f, observed):
    if (observed["eviction"], observed["sampling"]) != ("read", "balanced_same_graph"):
        raise ValueError("expected balanced read-only controls")
    predictions = f["controls"]
    rows = observed["rows"]
    if rows.keys() != predictions.keys():
        raise ValueError("controlled coverage changed")
    values, pairs = [], []
    for case, states in predictions.items():
        for state, forecast in states.items():
            topology(rows[case]["stages"][state], forecast)
            values.append(dict(case=case, cache=state, actual_us=median(rows[case]["times_us"][state]),
                               predicted_us=forecast["latency_us"]))
        for before in ("warm", "after_kv_write"):
            pairs.append(dict(kind="cache", case=case, before=before, after="cold", **compare(
                rows[case]["times_us"][before], rows[case]["times_us"]["cold"],
                {"resource": states[before]["latency_us"]}, {"resource": states["cold"]["latency_us"]})))
    for group in f["page_edges"]:
        names = [f"b{b}-k{k}" for b, k in group]
        state = "after_kv_write"
        for before, after in zip(names, names[1:]):
            pairs.append(dict(kind="page_edge", before=before, after=after, **compare(
                rows[before]["times_us"][state], rows[after]["times_us"][state],
                {"resource": predictions[before][state]["latency_us"]},
                {"resource": predictions[after][state]["latency_us"]})))
    return values, pairs


def passed(error):
    return bool(error.get("count") == 24 and error["ape_pct"]["p50"] < 15 and error["ape_pct"]["p90"] < 30)


def writer_contrasts(rows, probe):
    results = {}
    for kind in VARIANTS:
        predicted = {}
        for batch, layouts in probe["rows"][kind].items():
            for layout in ("update", "worker_layout", "conditioned"):
                kernel, = [s for s in layouts[layout] if "reshape_and_cache_flash_kernel" in s["kernel"]]
                predicted[batch, layout] = kernel["us"]
        selected = [row for row in rows.values() if row["case"]["cache"] == kind]
        results[kind] = {
            layout: duration_stats([dict(row, probe_us=predicted[str(row["case"]["b"]), layout]) for row in selected],
                                   "probe_us", "writer_us")
            for layout in ("update", "worker_layout", "conditioned")
        }
    return results


def score(lock, native_fp8, native_bf16, controls, writers, out):
    f, fa, ba, control, writer_probe = map(verified, (lock, native_fp8, native_bf16, controls, writers))
    if any(d["forecast_id"] != f["id"] for d in (fa, ba, control)) or (fa["precision"], ba["precision"]) != VARIANTS:
        raise ValueError("observations do not match the frozen FP8/BF16 panel")
    if writer_probe["id"] != f["profiles"]["fp8"]["provenance"]["writers"]:
        raise ValueError("the writer probe differs from the frozen evidence")
    rows = observed_rows(f, (fa, ba))
    metrics = {}
    for kind in VARIANTS:
        vals = [r for r in rows.values() if r["case"]["cache"] == kind]
        metrics[kind] = dict(core=duration_stats(vals, "predicted_us", "core_us"),
                             **(dict(legacy_core=duration_stats(vals, "legacy_us", "core_us")) if "legacy_us" in vals[0] else {}),
                             writer=duration_stats(vals, "predicted_writer_us", "writer_us"),
                             query_prepare=duration_stats(vals, "predicted_query_prepare_us", "query_prepare_us"))
        metrics[kind]["writer_pass"] = passed(metrics[kind]["writer"])
    controlled, pairs = controlled_pairs(f, control)
    pairs.extend(native_pairs(rows))
    direction = {kind: direction_summary([p for p in pairs if p["kind"] == kind], "resource")
                 for kind in ("shape", "cache", "page_edge", "bf16_to_fp8")}
    intervention = direction_summary([p for p in pairs if p["kind"] != "shape"], "resource")
    gate = (passed(metrics["fp8"]["core"]) and intervention["passed"] and direction["shape"]["passed"])
    doc = dict(forecast_id=f["id"], native_fp8_id=fa["id"], native_bf16_id=ba["id"], controls_id=control["id"],
               writer_probe_id=writer_probe["id"], writer_contrasts=writer_contrasts(rows, writer_probe),
               metrics=metrics, direction=direction, intervention_direction=intervention, gates_pass=gate,
               rows=rows, controlled=controlled, pairs=pairs)
    persist(out, dict(doc, id=digest(doc)))


def publish(lock, report, out):
    f, s = map(verified, (lock, report))
    if s["forecast_id"] != f["id"] or not s["gates_pass"] or f["source_sha256"] != sources():
        raise ValueError("FP8 native worker gates must pass before publication")
    profile = {k: v for k, v in f["profiles"]["fp8"].items() if k != "id"}
    profile["writer_pass"] = s["metrics"]["fp8"]["writer_pass"]
    profile["provenance"] = dict(profile["provenance"], worker_validation=s["id"])
    persist(out, dict(profile, id=digest(profile)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, fields in {
        "freeze": ("candidate", "survey", "primitive", "out"), "native": ("lock", "work", "out"),
        "controls": ("lock", "out"), "score": ("lock", "native_fp8", "native_bf16", "controls", "writers", "out"),
        "publish": ("lock", "report", "out"),
    }.items():
        command = sub.add_parser(action)
        for field in fields:
            command.add_argument(field, type=Path)
        if action == "native":
            command.add_argument("--precision", choices=VARIANTS, required=True)
    a = parser.parse_args()
    if a.action == "freeze":
        freeze(a.candidate, a.survey, a.primitive, a.out)
    elif a.action == "native":
        collect_native(a.lock, a.work, a.out, a.precision)
    elif a.action == "controls":
        collect_controls(a.lock, a.out)
    elif a.action == "score":
        score(a.lock, a.native_fp8, a.native_bf16, a.controls, a.writers, a.out)
    else:
        publish(a.lock, a.report, a.out)
