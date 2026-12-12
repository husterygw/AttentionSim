"""Frozen native P32 E4M3 MLA and matched BF16 worker validation."""

import argparse
from collections import defaultdict
import csv
import gzip
from itertools import product
import json
from math import log2
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import worker_bf16 as bf16, worker_fp8 as fp8
from attention_sim.hardware.resource import load_resource
from harness.calibration.worker_mla import card, geometry
from harness.collect import worker_attention
from harness.native import persist, sha
from harness.validation import worker_mla as prior
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.evidence import matches_source, legacy_fields
from harness.validation.worker_paged_decode import compare, direction_summary


FORMATS = ("fp8", "bf16")
BOUNDARIES = ("core", "q_core")
CACHE_SHAPES = ((1, 351), (2, 575), (4, 861), (8, 687), (16, 345), (32, 147),
                (1, 65), (2, 145), (4, 513), (8, 577), (16, 257), (32, 63))
CONFIRM_CACHE_SHAPES = ((1, 379), (2, 597), (4, 885), (8, 723), (16, 363), (32, 155),
                        (1, 79), (2, 161), (4, 543), (8, 595), (16, 269), (32, 77))


def holdout(probes, dispatch, bf16_query, *, confirmation=False, readiness=None):
    used = prior.used_shapes(probes, dispatch)
    used.update((r["batch"], r["length"]) for r in bf16_query["rows"])
    used.update(CACHE_SHAPES)
    if confirmation:
        used.update(CONFIRM_CACHE_SHAPES)
        used.update((r["b"], r["p"] + 1) for r in holdout(probes, dispatch, bf16_query))
        if readiness:
            used.update((r["batch"], r["length"]) for r in readiness["rows"])
    archived = prior.ROOT / "data/raw/b200"
    old = json.loads((archived / "mla/fp8_decode.json").read_text())
    used.update((b, k) for b, h, k in (r["shape"] for r in old["rows"]) if h == bf16.HEADS)
    bf16_probe = archived / "resource/worker_mla"
    for prior_confirmation in (False, True):
        old_rows = prior.panel(verified(bf16_probe / "cache_probe.json"), verified(bf16_probe / "native_dispatch.json"),
                               confirmation=prior_confirmation)
        used.update((r["b"], r["p"] + 1) for r in old_rows)
    catalog = defaultdict(set)
    with gzip.open(prior.CATALOG, "rt") as f:
        for r in csv.DictReader(f):
            if r["phase"] != "generation" or int(r["num_heads"]) != bf16.HEADS:
                continue
            b, k = int(r["batch_size"]), int(r["step"])
            if b in bf16.BATCHES and 2 <= k < 8192 and b * k <= 8192:
                catalog[b].add(k)
    rows = []
    offsets = (0, -1, 1, -5, 5, -9, 9, -13, 13, -21, 21, -25, 25)
    for b in bf16.BATCHES:
        for hint in (33, 129, min(516, 8192 // b - 35), min(6144, 8192 // b - 1)):
            choices = [(k + d, k) for k, d in product(catalog[b], offsets)
                       if 2 <= k + d < 8192 and b * (k + d) <= 8192 and (b, k + d) not in used]
            k, origin = min(choices, key=lambda r: (abs(log2(r[0] / hint)) + .05 * (r[0] != r[1]), *r))
            used.add((b, k))
            for kind in FORMATS:
                rows.append(dict(id=f"{kind}-b{b}-k{k}", b=b, q=1, p=k - 1, kind="mla_paged", phase="decode", cache=kind,
                                 capture_decode_stages=True, catalog_length=origin))
    return rows


def spec(kind, b, k, *, state="after_kv_write", pages=None, boundary="core"):
    intent = prior.spec(b, k, state=state, pages=pages, boundary=boundary)
    if kind == "fp8":
        intent["kv_dtype"] = fp8.FORMAT
    return intent


def source_hashes():
    return {"bf16": sha(bf16.__file__), "fp8": sha(fp8.__file__)}


def freeze(candidate, probes, dispatch, bf16_query, out, *, confirmation=False, readiness=None):
    hardware = load_resource()
    profiles = {"fp8": fp8.load_worker_profile(hardware, candidate), "bf16": bf16.load_worker_profile(hardware)}
    models = {"fp8": fp8, "bf16": bf16}
    query = verified(bf16_query)
    bf16_query_us = {r["batch"]: r["query"]["us"] for r in query["rows"]}
    extra_probe = verified(readiness) if readiness else None
    if extra_probe and (not confirmation or profiles["fp8"]["provenance"].get("cache_readiness") != extra_probe["id"]):
        raise ValueError("the independent readiness calibration must precede the confirmation panel")
    rows = holdout(verified(probes), verified(dispatch), query, confirmation=confirmation, readiness=extra_probe)
    predictions = {}
    for r in rows:
        kind, b, k = r["cache"], r["b"], r["p"] + 1
        model = models[kind]
        core = model.predict(spec(kind, b, k), hardware, profiles[kind])
        writer = model.predict(spec(kind, b, k, boundary="kv_update"), hardware, profiles[kind])
        if core["status"] != "estimated" or writer["status"] != "estimated":
            raise ValueError(f"missing native forecast for {r['id']}")
        if kind == "bf16":
            core["query_prepare_us"] = bf16_query_us[b]
            core["q_core_us"] = bf16_query_us[b] + core["latency_us"]
        predictions[r["id"]] = dict(core=core, writer=writer)
    controls = [dict(batch=b, length=k, forecasts={s: fp8.predict(spec("fp8", b, k, state=s), hardware, profiles["fp8"])
                                                   for s in bf16.STATES})
                for b, k in (CONFIRM_CACHE_SHAPES if confirmation else CACHE_SHAPES)]
    f = dict(rows=rows, profiles=profiles, predictions=predictions, controls=controls, bf16_query_id=query["id"],
             model_sha256=source_hashes(), hardware_id=hardware["id"], catalog_sha256=sha(prior.CATALOG))
    persist(out, dict(f, id=digest(f)))


def native(lock, work, out, precision):
    from harness.validation.dsa_resource import require_b200

    f = verified(lock)
    meta = require_b200()
    rows = [r for r in f["rows"] if r["cache"] == precision]
    worker_attention.run(rows, work, 3, False, retry_errors=True, capture_pages=True)
    doc = dict(meta, forecast_id=f["id"], precision=precision,
               rows=[json.loads((work / f"{r['id']}.json").read_text()) for r in rows])
    persist(out, dict(doc, id=digest(doc)))


def controls(lock, out):
    from microbench.worker_mla import collect, environment

    f = verified(lock)
    with environment():
        collect(((r["batch"], r["length"]) for r in f["controls"]), out, forecast_id=f["id"], fp8=True)


def check_launch(stages, forecast, *, low):
    if card(stages, fp8=low) != forecast["launch"] or [s["launch"]["grid"] for s in stages] != geometry(
            forecast["geometry"], forecast["launch"]):
        raise ValueError(f"MLA worker launch differs from the frozen dispatch: {stages}")


def observations(f, raw, hardware):
    results = {}
    for cohort in raw:
        kind, model = ("fp8", fp8) if cohort["precision"] == "fp8" else ("bf16", bf16)
        cases = [r for r in f["rows"] if r["cache"] == kind]
        for r, row in zip(cases, cohort["rows"], strict=True):
            name, b, k = r["id"], r["b"], r["p"] + 1
            if r != row["case"] or row.get("error") or row["vllm"] != "0.32.0":
                raise ValueError(f"native MLA case failed: {name}, {row.get('error')}")
            expected = f["predictions"][name]["core"]
            sample = {m: [] for m in ("main_us", "merge_us", "core_us", "q_core_us", "query_us", "writer_us")}
            layer, = [x for rank in row["layer_cache_specs"] for x in rank.values()]
            dtypes = ("torch.uint8", "torch.float8_e4m3fn") if kind == "fp8" else ("torch.bfloat16",)
            if layer["bytes_per_page"] != model.PAGE_BYTES or layer["dtype"] not in dtypes:
                raise ValueError("native latent cache dtype or page size changed")
            for pages, (step,) in zip(row["decode_pages"], row["samples"], strict=True):
                trace = step["core"]["timeline"]
                check_launch(trace, expected, low=kind == "fp8")
                if (pages["graph_batch"], pages["lengths"], pages["page_size"], step["graph_launches"]) != (b, [k] * b, bf16.PAGE, 1):
                    raise ValueError("native graph batch or settled page metadata differs")
                actual = model.predict(spec(kind, b, k, pages=pages["rows"]), hardware, f["profiles"][kind])
                if expected["traffic"] != actual.get("traffic") or actual.get("latency_us") != expected["latency_us"]:
                    raise ValueError("real MLA page tables differ from the frozen allocation model")
                if not step.get("q_core") or not step.get("query_prepare") or not step.get("kv_update"):
                    raise ValueError(f"native Q or KV phase was not identified for {name}")
                sample["main_us"].append(trace[0]["duration_us"])
                if len(trace) > 1:
                    sample["merge_us"].append(trace[1]["duration_us"])
                sample["core_us"].append(step["core"]["busy_us"])
                sample["q_core_us"].append(step["q_core"]["busy_us"])
                sample["query_us"].append(step["query_prepare"]["busy_us"])
                sample["writer_us"].append(step["kv_update"]["busy_us"])
            if len(sample["core_us"]) != 3:
                raise ValueError("expected three native worker repeats")
            resource = dict(core_us=expected["latency_us"], main_us=expected["main_us"], merge_us=expected["merge_us"],
                            q_core_us=expected["q_core_us"], query_us=expected["query_prepare_us"],
                            writer_us=f["predictions"][name]["writer"]["latency_us"])
            results[name] = dict(case=r, measured=sample, resource=resource, **legacy_fields(expected))
    return results


def stats(rows, key, model):
    matched = [r for r in rows if r["measured"][key] and key in r[model]]
    actual = [r["measured"][key] for r in matched]
    predicted = [r[model][key] for r in matched]
    return dict(count=len(matched), ape_pct=percentiles(ape(predicted, actual)),
                abs_us=percentiles([abs(x - median(v)) for x, v in zip(predicted, actual, strict=True)]),
                bias_us=median(x - median(v) for x, v in zip(predicted, actual, strict=True)))


def warmed_controls(f, raw):
    if raw["protocol"] != "balanced_read_eviction" or raw["kv_dtype"] != fp8.FORMAT:
        raise ValueError("cache controls require balanced read-only eviction and E4M3")
    values, pairs = [], []
    for case, observed in zip(f["controls"], raw["rows"], strict=True):
        if (case["batch"], case["length"]) != (observed["batch"], observed["length"]):
            raise ValueError("cache control has a different shape")
        predictions, samples = case["forecasts"], {}
        for state, stages in observed["states"].items():
            result = predictions[state]
            check_launch(stages, result, low=True)
            samples[state] = [sum(t) for t in zip(*(s["samples_us"] for s in stages), strict=True)]
            values.append(dict(batch=case["batch"], length=case["length"], state=state, actual_us=median(samples[state]),
                               predicted_us=result["latency_us"]))
        for state in ("warm", "after_kv_write"):
            pairs.append(dict(kind="cache", batch=case["batch"], length=case["length"], before=state, after="cold", **compare(
                samples[state], samples["cold"], {"resource": predictions[state]["latency_us"]},
                {"resource": predictions["cold"]["latency_us"]})))
    return values, pairs


def met(error):
    return error["count"] == 24 and error["ape_pct"]["p50"] < 15 and error["ape_pct"]["p90"] < 30


def score(lock, native_fp8, native_bf16, controls, out):
    f, a, b, c = map(verified, (lock, native_fp8, native_bf16, controls))
    hw = load_resource()
    if (any(x["forecast_id"] != f["id"] for x in (a, b, c)) or not matches_source(f, source_hashes())
        or f["hardware_id"] != hw["id"] or (a["precision"], b["precision"]) != FORMATS):
        raise ValueError("native worker measurements do not match the FP8 MLA forecast")
    if a.get("uuid") != b.get("uuid"):
        raise ValueError("precision comparisons require the same physical B200")
    obs = observations(f, (a, b), hw)
    metrics = {}
    for kind in FORMATS:
        rows = [r for r in obs.values() if r["case"]["cache"] == kind]
        metrics[kind] = {k: {m: stats(rows, k, m) for m in ("resource", "legacy") if k in rows[0].get(m, {})}
                         for k in rows[0]["measured"]}
    values, pairs = warmed_controls(f, c)
    paired = defaultdict(dict)
    for r in obs.values():
        paired[r["case"]["b"], r["case"]["p"] + 1][r["case"]["cache"]] = r
    for (b, k), rows in paired.items():
        a, z = rows["bf16"], rows["fp8"]
        for boundary in BOUNDARIES:
            key = boundary + "_us"
            pairs.append(dict(kind="precision", boundary=boundary, batch=b, length=k, **compare(
                a["measured"][key], z["measured"][key], {"resource": a["resource"][key]},
                {"resource": z["resource"][key]}, worker=True)))
    cache = direction_summary([p for p in pairs if p["kind"] == "cache"], "resource")
    precision = {k: direction_summary([p for p in pairs if p.get("boundary") == k], "resource") for k in BOUNDARIES}
    verified_boundaries = [k for k in BOUNDARIES if met(metrics["fp8"][k + "_us"]["resource"])
                           and cache["passed"] and precision[k]["passed"]]
    doc = dict(forecast_id=f["id"], metrics=metrics, rows=list(obs.values()), control_rows=values, pairs=pairs,
               cache_direction=cache, precision_direction=precision, verified_boundaries=verified_boundaries,
               writer_pass=met(metrics["fp8"]["writer_us"]["resource"]))
    persist(out, dict(doc, id=digest(doc)))


def publish(lock, report, out):
    f, s = map(verified, (lock, report))
    if s["forecast_id"] != f["id"] or f["model_sha256"] != source_hashes() or not s["verified_boundaries"]:
        raise ValueError("E4M3 MLA needs an independently verified native boundary")
    p = {k: v for k, v in f["profiles"]["fp8"].items() if k != "id"}
    p.update(verified_boundaries=s["verified_boundaries"], writer_pass=s["writer_pass"],
             provenance=dict(p["provenance"], worker_validation=s["id"]))
    persist(out, dict(p, id=digest(p)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, fields in {"freeze": ("candidate", "probes", "dispatch", "bf16_query", "out"),
        "native": ("lock", "work", "out"), "controls": ("lock", "out"),
        "score": ("lock", "native_fp8", "native_bf16", "controls", "out"), "publish": ("lock", "report", "out")}.items():
        command = sub.add_parser(action)
        for field in fields:
            command.add_argument(field, type=Path)
        if action == "native":
            command.add_argument("--precision", choices=FORMATS, required=True)
        if action == "freeze":
            command.add_argument("--confirmation", action="store_true")
            command.add_argument("--readiness", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.candidate, a.probes, a.dispatch, a.bf16_query, a.out, confirmation=a.confirmation, readiness=a.readiness)
    elif a.action == "native":
        native(a.lock, a.work, a.out, a.precision)
    elif a.action == "controls":
        controls(a.lock, a.out)
    elif a.action == "score":
        score(a.lock, a.native_fp8, a.native_bf16, a.controls, a.out)
    else:
        publish(a.lock, a.report, a.out)
