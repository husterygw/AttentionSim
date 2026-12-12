"""Native-worker validation for BF16 absorbed MLA from a frozen resource forecast."""

import argparse
import csv
import gzip
import json
from itertools import product
from math import log2
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import worker_bf16 as mla
from attention_sim.hardware.resource import load_resource
from harness.calibration.worker_mla import card, geometry
from harness.collect import worker_attention
from harness.native import persist, sha
from harness.suites.mla_worker_decode import CATALOG, PRIMITIVE_BATCHES, PRIMITIVE_LENGTHS
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.evidence import matches_source, legacy_fields
from harness.validation.worker_paged_decode import compare, direction_summary


ROOT = Path(__file__).resolve().parents[2]
CACHE_CASES = ((1, 401), (2, 611), (4, 874), (8, 671), (16, 353), (32, 145))
PAGE_CASES = tuple(tuple((b, k) for k in (31, 32, 33)) for b in (1, 4))
DISPATCH_CASES = tuple(tuple((b, k) for b in (1, 2, 4)) for k in (67, 477, 941))
CONFIRM_CACHE = ((1, 413), (2, 627), (4, 892), (8, 683), (16, 367), (32, 149))
CONFIRM_PAGES = tuple(tuple((b, k) for k in (63, 64, 65)) for b in (1, 4))
CONFIRM_DISPATCH = tuple(tuple((b, k) for b in (1, 2, 4)) for k in (71, 483, 949))


def used_shapes(probes, dispatch):
    used = {(r["batch"], r["length"]) for r in probes["rows"]}
    used.update((r["case"]["b"], r["case"]["p"] + 1) for r in dispatch["rows"])
    used.update(product(PRIMITIVE_BATCHES, PRIMITIVE_LENGTHS))
    folder = ROOT / "data/raw/b200/mla"
    for name in ("worker_decode_holdout", "worker_module_holdout", "worker_module_initial_holdout"):
        with gzip.open(folder / f"{name}.json.gz", "rt") as f:
            archive = json.load(f)
        for row in archive["rows"]:
            c = row["case"]
            if c.get("phase") == "generation" and c.get("h") == mla.HEADS and c.get("q") == 1:
                used.add((c["b"], c["p"] + 1))
    return used


def panel(probes, dispatch, *, confirmation=False):
    used = used_shapes(probes, dispatch)
    used.update((*CACHE_CASES, *CONFIRM_CACHE, *(pair for group in (*PAGE_CASES, *DISPATCH_CASES, *CONFIRM_PAGES,
                                                                   *CONFIRM_DISPATCH) for pair in group)))
    if confirmation:
        used.update((r["b"], r["p"] + 1) for r in panel(probes, dispatch))
    origins = {b: set() for b in mla.BATCHES}
    with gzip.open(CATALOG, "rt") as f:
        for r in csv.DictReader(f):
            if r["phase"] == "generation" and int(r["num_heads"]) == mla.HEADS:
                b, k = int(r["batch_size"]), int(r["step"])
                if b in origins and 2 <= k < 8192 and b * k <= 8192:
                    origins[b].add(k)
    rows = []
    offsets = (0, -3, 3, -7, 7, -15, 15, -19, 19)
    if confirmation:
        offsets += (-1, 1, -5, 5, -9, 9, -11, 11, -13, 13, -17, 17, -23, 23)
    for b, hints in ((b, (32, 125, min(541, 8192 // b - 33), min(4540, 8192 // b - 1))) for b in mla.BATCHES):
        for hint in hints:
            choices = [(k + d, k) for k, d in product(origins[b], offsets)
                       if 2 <= k + d < 8192 and b * (k + d) <= 8192 and (b, k + d) not in used]
            k, base = min(choices, key=lambda p: (abs(log2(p[0] / hint)) + .08 * (p[0] != p[1]), *p))
            used.add((b, k))
            rows.append(dict(id=f"mla-b{b}-k{k}", kind="mla_paged", b=b, p=k - 1, q=1, phase="decode",
                             cache="bf16", catalog_length=base))
    return rows


def spec(batch, length, *, state="after_kv_write", pages=None, boundary="core"):
    requests = [dict(id=f"r{i}", query_tokens=1, past_tokens=length - 1) for i in range(batch)]
    if pages is not None:
        for request, table in zip(requests, pages, strict=True):
            request["pages"] = table
    return dict(family="mla", execution="vllm_worker", boundary=boundary, requests=requests, cache=state)


def freeze(candidate, probes, dispatch, out, *, confirmation=False):
    hardware = load_resource()
    profile = mla.load_worker_profile(hardware, candidate)
    rows = panel(verified(probes), verified(dispatch), confirmation=confirmation)
    predictions = {}
    for r in rows:
        b, k = r["b"], r["p"] + 1
        predictions[r["id"]] = {boundary: mla.predict(spec(b, k, boundary=boundary), hardware, profile)
                                for boundary in ("core", "kv_update")}
    controls = {}
    cache_cases, page_cases, dispatch_cases = ((CONFIRM_CACHE, CONFIRM_PAGES, CONFIRM_DISPATCH) if confirmation else
                                               (CACHE_CASES, PAGE_CASES, DISPATCH_CASES))
    for b, k in (*cache_cases, *(pair for group in (*page_cases, *dispatch_cases) for pair in group)):
        controls[f"b{b}-k{k}"] = {s: mla.predict(spec(b, k, state=s), hardware, profile) for s in mla.STATES}
    doc = dict(rows=rows, profile=profile, predictions=predictions, controls=controls, cache_cases=cache_cases,
               page_cases=page_cases, dispatch_cases=dispatch_cases, source_sha256=sha(mla.__file__),
               hardware_id=hardware["id"], catalog_sha256=sha(CATALOG))
    persist(out, dict(doc, id=digest(doc)))


def collect_native(lock, work, out):
    f = verified(lock)
    worker_attention.run(f["rows"], work, 3, False, capture_pages=True, retry_errors=True)
    doc = dict(forecast_id=f["id"], rows=[json.loads((work / f"{r['id']}.json").read_text()) for r in f["rows"]])
    persist(out, dict(doc, id=digest(doc)))


def collect_controls(lock, out):
    from microbench.worker_mla import collect, environment

    f = verified(lock)
    with environment():
        collect((*f["cache_cases"], *(pair for groups in (f["page_cases"], f["dispatch_cases"])
                                     for group in groups for pair in group)), out, forecast_id=f["id"])


def check_launch(timeline, prediction):
    if card(timeline) != prediction["launch"] or [s["launch"]["grid"] for s in timeline] != geometry(
            prediction["geometry"], prediction["launch"]):
        raise ValueError(f"native stage or launch does not match the frozen MLA recipe: {timeline}")


def observations(f, native, hardware):
    results = []
    for case, actual in zip(f["rows"], native["rows"], strict=True):
        name, b, length = case["id"], case["b"], case["p"] + 1
        if case != actual["case"] or actual.get("error"):
            raise ValueError(f"invalid native holdout shape {name}: {actual.get('error')}")
        expected = f["predictions"][name]["core"]
        time = {k: [] for k in ("main_us", "core_us", "merge_us", "writer_us")}
        specs = [v for group in actual["layer_cache_specs"] for v in group.values()]
        if len(specs) != 1 or specs[0]["bytes_per_page"] != mla.PAGE_BYTES or specs[0]["dtype"] != "torch.bfloat16":
            raise ValueError("native MLA cache page layout differs from the profile")
        for pages, (step,) in zip(actual["decode_pages"], actual["samples"], strict=True):
            timeline = step["core"]["timeline"]
            check_launch(timeline, expected)
            if (pages["lengths"] != [length] * b or pages["graph_batch"] != b or pages["page_size"] != mla.PAGE
                or step["graph_launches"] != 1):
                raise ValueError("native MLA physical page or graph geometry differs from the score case")
            replay = mla.predict(spec(b, length, pages=pages["rows"]), hardware, f["profile"])
            if replay.get("traffic") != expected["traffic"] or replay.get("latency_us") != expected["latency_us"]:
                raise ValueError("actual page IDs violate the frozen private-page assumptions")
            time["main_us"].append(timeline[0]["duration_us"])
            time["core_us"].append(step["core"]["busy_us"])
            if len(timeline) == 2:
                time["merge_us"].append(timeline[1]["duration_us"])
            if step["kv_update"]:
                time["writer_us"].append(step["kv_update"]["busy_us"])
        if len(time["main_us"]) != 3:
            raise ValueError(f"expected three matching MLA repeats for {name}")
        results.append({"case": case, "measured": time, "resource": dict(core_us=expected["latency_us"],
                         main_us=expected["main_us"], merge_us=expected["merge_us"],
                         writer_us=f["predictions"][name]["kv_update"]["latency_us"]), **legacy_fields(expected)})
    return results


def stats(rows, key, model):
    selected = [r for r in rows if r["measured"][key] and key in r[model]]
    forecast = [r[model][key] for r in selected]
    actual = [r["measured"][key] for r in selected]
    return dict(count=len(selected), ape_pct=percentiles(ape(forecast, actual)),
                abs_us=percentiles([abs(a - median(b)) for a, b in zip(forecast, actual, strict=True)]))


def interventions(f, controls):
    observed = {f"b{r['batch']}-k{r['length']}": r for r in controls["rows"]}
    if observed.keys() != f["controls"].keys() or controls["protocol"] != "balanced_read_eviction":
        raise ValueError("controlled MLA evidence differs from frozen shapes or protocol")
    times, pairs, detail = {}, [], []
    for key, predicted in f["controls"].items():
        times[key] = {}
        for state, stages in observed[key]["states"].items():
            check_launch(stages, predicted[state])
            bundle = [sum(t) for t in zip(*(s["samples_us"] for s in stages), strict=True)]
            times[key][state] = bundle
            detail.append(dict(case=key, state=state, actual_us=median(bundle), predicted_us=predicted[state]["latency_us"]))
        for before in ("warm", "after_kv_write"):
            pairs.append(dict(kind="cache", case=key, before=before, after="cold", **compare(
                times[key][before], times[key]["cold"], {"resource": predicted[before]["latency_us"]},
                {"resource": predicted["cold"]["latency_us"]})))

    for kind, groups in (("page_edge", f["page_cases"]), ("dispatch", f["dispatch_cases"])):
        state = "after_kv_write"
        for group in groups:
            ids = [f"b{b}-k{k}" for b, k in group]
            for a, b in zip(ids, ids[1:]):
                pairs.append(dict(kind=kind, before=a, after=b, **compare(
                    times[a][state], times[b][state], {"resource": f["controls"][a][state]["latency_us"]},
                    {"resource": f["controls"][b][state]["latency_us"]})))
    return detail, pairs


def score(lock, native, controls, out):
    f, a, c = map(verified, (lock, native, controls))
    if a["forecast_id"] != f["id"] or c["forecast_id"] != f["id"]:
        raise ValueError("measured data did not use the MLA freeze")
    hardware = load_resource()
    if not matches_source(f, sha(mla.__file__)) or f["hardware_id"] != hardware["id"]:
        raise ValueError("model or hardware changed after forecast freeze")
    rows = observations(f, a, hardware)
    metrics = {key: {model: stats(rows, key, model) for model in ("resource", "legacy")
                     if key in rows[0].get(model, {})} for key in ("main_us", "core_us", "merge_us", "writer_us")}
    values, pairs = interventions(f, c)
    direction = {kind: direction_summary([p for p in pairs if p["kind"] == kind], "resource")
                 for kind in ("cache", "page_edge", "dispatch")}
    controlled = direction_summary([p for p in pairs if p["kind"] != "page_edge"], "resource")
    errors = [metrics[key]["resource"]["ape_pct"] for key in ("main_us", "core_us")]
    passed = (len(rows) == 24 and all(e["p50"] < 15 and e["p90"] < 30 for e in errors)
              and direction["cache"]["passed"] and direction["dispatch"]["passed"])
    doc = dict(forecast_id=f["id"], native_id=a["id"], controls_id=c["id"], metrics=metrics,
               direction=direction, intervention_direction=controlled, gates_pass=passed,
               controls=values, pairs=pairs, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


def publish(lock, report, out):
    f, s = map(verified, (lock, report))
    if s["forecast_id"] != f["id"] or not s["gates_pass"] or f["source_sha256"] != sha(mla.__file__):
        raise ValueError("MLA main, core and intervention gates must pass before publication")
    p = {k: v for k, v in f["profile"].items() if k != "id"}
    p["provenance"] = dict(p["provenance"], worker_validation=s["id"])
    persist(out, dict(p, id=digest(p)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, fields in {"freeze": ("candidate", "probes", "dispatch", "out"), "native": ("lock", "work", "out"),
                           "controls": ("lock", "out"), "score": ("lock", "native", "controls", "out"),
                           "publish": ("lock", "report", "out")}.items():
        command = sub.add_parser(action)
        for field in fields:
            command.add_argument(field, type=Path)
        if action == "freeze":
            command.add_argument("--confirmation", action="store_true")
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.candidate, a.probes, a.dispatch, a.out, confirmation=a.confirmation)
    elif a.action == "native":
        collect_native(a.lock, a.work, a.out)
    elif a.action == "controls":
        collect_controls(a.lock, a.out)
    elif a.action == "score":
        score(a.lock, a.native, a.controls, a.out)
    else:
        publish(a.lock, a.report, a.out)
