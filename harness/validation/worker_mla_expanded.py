"""Freeze and compare BF16 expanded MLA with real B200 vLLM worker steps."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from itertools import product
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import worker_expanded as mla
from attention_sim.hardware.resource import load_resource
from harness.calibration.worker_mla_expanded import match
from harness.collect.worker_mla_expanded import collect_frozen, label
from harness.native import persist, sha
from harness.validation.dsa_resource import ape, percentiles
from harness.validation.mla_eval import verified
from harness.validation.evidence import matches_source, legacy_fields
from harness.validation.worker_paged_decode import compare, direction_summary


ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "configs/suites/mla"
PHASES = ("prefill", "chunk")
BOUNDARIES = ("core", "forward_mha")
CONTROLS = ((1, 59, 1632, 1024), (1, 141, 2816, 1536), (1, 301, 4288, 2048),
            (2, 83, 1728, 2048), (2, 131, 2880, 2048), (2, 267, 3744, 4096),
            (4, 69, 1472, 2048), (4, 233, 3200, 4096), (8, 79, 2080, 8192), (8, 111, 2112, 8192),
            (8, 53, 5120, 16384), (8, 161, 4352, 16384))


def known_shapes(first, history, pilot):
    used = {(r["batch"], r["query"], r["past"]) for doc in (first, history) for r in doc["rows"]}
    used.update(tuple(r["case"][k] for k in ("b", "q", "p")) for r in pilot["rows"])
    used.update((b, q, p) for b, q, p, _ in CONTROLS)
    folder = ROOT / "data/raw/b200/mla"
    for path in folder.glob("*holdout.json*"):
        op = gzip.open if path.suffix == ".gz" else open
        with op(path, "rt") as f:
            data = json.load(f)
        for r in data.get("rows", ()):
            if isinstance(r.get("case"), dict):
                c = r["case"]
                if c.get("h") == mla.HEADS and c.get("q", 1) > 1:
                    used.add((c["b"], c["q"], c["p"]))
            elif len(r.get("shape", ())) == 4:
                b, h, p, q = r["shape"]
                if h == mla.HEADS:
                    used.add((b, q, p))
            elif len(r.get("shape", ())) == 3:
                b, h, q = r["shape"]
                if h == mla.HEADS:
                    used.add((b, q, 0))
    with gzip.open(ROOT / "data/raw/b200/worker_attention/followup_worker.json.gz", "rt") as f:
        for row in json.load(f):
            c = row.get("case", {})
            if c.get("kind") == "mla" and c.get("phase") == "chunk":
                used.add((c["b"], c["q"], c["p"]))
    return used


def catalog(name, field):
    values = {b: set() for b in mla.BATCHES}
    with gzip.open(CATALOG / name, "rt") as f:
        for r in csv.DictReader(f):
            b = int(r["batch"])
            if b in values and int(r["heads"]) == mla.HEADS:
                values[b].add(int(r[field]))
    return values


def panel(first, history, pilot):
    used = known_shapes(first, history, pilot)
    context = catalog("context.csv.gz", "prompt_tokens")
    history_lengths = catalog("catalog.csv.gz", "kv_tokens")
    rows = []

    def append(b, q, p, q_origin, p_origin):
        phase = "chunk" if p else "prefill"
        used.add((b, q, p))
        rows.append(dict(id=f"{phase}-b{b}-q{q}-p{p}", kind="mla", phase=phase, b=b, q=q, p=p,
                         cache="bf16", capture_max_length=mla.MODEL_LENGTH, catalog_q=q_origin, catalog_p=p_origin))

    for b in mla.BATCHES:
        for anchor, tail in ((128, -1), (128, 1), (256, -1), (256, 1), (512, 1), (1024, -1)):
            if anchor not in context[b]:
                raise ValueError("missing catalog prompt shape")
            q = next(anchor + tail * d for d in range(1, 25)
                     if (b, anchor + tail * d, 0) not in used and b * (anchor + tail * d) <= 8192)
            append(b, q, 0, anchor, None)

    short = ((63, 256), (125, 1024), (157, 2624), (257, 4224), (469, 6080))
    choices = {b: short if b < 8 else ((57, 768), (125, 2560), (351, 7168)) for b in mla.BATCHES}
    choices[8] += ((37, 8256), (89, 8352), (131, 8640), (173, 9056), (235, 9760), (339, 12160))
    for b, targets in choices.items():
        q_catalog = [(n + d, n) for n, d in product(context[b], range(-112, 113)) if 16 <= n + d <= 768]
        p_catalog = [(n + d, n) for n, d in product(history_lengths[b], range(-4096, 4097, 32))
                     if 32 <= n + d < mla.MODEL_LENGTH and (n + d) % 32 == 0]
        for q_hint, p_hint in targets:
            q, q_origin = min(q_catalog, key=lambda r: (abs(r[0] - q_hint) + .01 * abs(r[0] - r[1]), *r))
            valid = [(p, n) for p, n in p_catalog if (b, q, p) not in used and q + p <= mla.MODEL_LENGTH
                     and ((b * p > mla.WORKSPACE) == (b * p_hint > mla.WORKSPACE))]
            p, p_origin = min(valid, key=lambda r: (abs(r[0] - p_hint) + .01 * abs(r[0] - r[1]), *r))
            append(b, q, p, q_origin, p_origin)
    return rows


def spec(b, q, p, *, workspace=mla.WORKSPACE, pages=None, boundary="forward_mha"):
    requests = [dict(id=f"r{i}", query_tokens=q, past_tokens=p) for i in range(b)]
    if pages is not None:
        for row, ids in zip(requests, pages, strict=True):
            row["pages"] = ids
    return dict(family="mla", execution="vllm_worker", boundary=boundary, requests=requests, workspace_tokens=workspace)


def freeze(candidate, first, history, pilot, out):
    hardware = load_resource()
    profile = mla.load_worker_profile(hardware, candidate)
    rows = panel(verified(first), verified(history), verified(pilot))
    predictions, controls = {}, []
    for r in rows:
        s = spec(r["b"], r["q"], r["p"])
        result = mla.predict(s, hardware, profile)
        if result["status"] != "estimated":
            raise ValueError(result)
        predictions[r["id"]] = dict(resource=result)
    for b, q, p, small in CONTROLS:
        controls.append(dict(geometry=(b, q, p), predictions={str(w): mla.predict(spec(b, q, p, workspace=w), hardware, profile)
                                                            for w in (mla.WORKSPACE, small)}))
    doc = dict(profile=profile, rows=rows, predictions=predictions, controls=controls,
               source_sha256=sha(mla.__file__), hardware_id=hardware["id"])
    persist(out, dict(doc, id=digest(doc)))


def controls(lock, out):
    from microbench.worker_mla_expanded import collect

    f = verified(lock)
    collect(((*r["geometry"], int(w)) for r in f["controls"] for w in r["predictions"]), out, forecast_id=f["id"])


def metrics(predicted, actual):
    return dict(count=len(predicted), ape_pct=percentiles(ape(predicted, actual)),
                abs_us=percentiles([abs(a - median(b)) for a, b in zip(predicted, actual, strict=True)]))


def worker_results(f, data, hardware):
    score_rows, stages = [], defaultdict(list)
    for r, observed in zip(f["rows"], data, strict=True):
        if r != observed["case"] or len(observed["samples"]) != 3:
            raise ValueError("native worker shape or repeat count changed")
        cache_specs = [v for rank in observed["layer_cache_specs"] for v in rank.values()]
        if (len(cache_specs) != 1 or cache_specs[0]["dtype"] != "torch.bfloat16" or
            cache_specs[0]["bytes_per_page"] != mla.PAGE * mla.LATENT_BYTES):
            raise ValueError("native layer cache does not match BF16 MLA storage")
        b, q, p = (r[x] for x in ("b", "q", "p"))
        forecast = f["predictions"][r["id"]]
        expected = forecast["resource"]
        actual = {k: [] for k in (*BOUNDARIES, "kv_update")}
        grouped_times = defaultdict(list)
        for sample in observed["samples"]:
            g = sample["geometry"]
            if ((g["past"], g["query"], g["page_size"], g["backend"]) != ([p] * b, [q] * b, mla.PAGE, "FLASH_ATTN")
                or g["chunks"] != expected["history_chunks"]):
                raise ValueError(f"native metadata differs from frozen request {r}: {g}")
            case = mla.parse(spec(b, q, p, pages=g["rows"]))  # Validates complete private page tables.
            if (case.batch, case.query, case.past) != (b, q, p):
                raise ValueError("physical page geometry differs from the freeze")
            for j, (prediction, events) in enumerate(match(expected["stages"], sample["stages"])):
                grouped_times[j].append(sum(e["duration_us"] for e in events))
            for k in actual:
                actual[k].append(sample["times_us"][k])
        for stage, timing in zip(expected["stages"], grouped_times.values(), strict=True):
            stages[r["phase"], f"{stage['segment']}_{stage['kind']}"].append((stage["duration_us"], timing))
        score_rows.append(dict(case=r, measured=actual, resource=expected["boundary_us"], **legacy_fields(forecast),
                               chunks=len(expected["history_chunks"])))
    return score_rows, {f"{phase}/{k}": metrics(*zip(*xs, strict=True)) for (phase, k), xs in stages.items()}


def workspace_results(f, raw):
    observed = iter(raw["rows"])
    pairs, values = [], []
    for case in f["controls"]:
        b, q, p = case["geometry"]
        timing = {}
        for w, forecast in case["predictions"].items():
            r = next(observed)
            if (r["batch"], r["query"], r["past"], r["workspace"], r["chunks"]) != (b, q, p, int(w), forecast["history_chunks"]):
                raise ValueError("workspace test changed native chunk geometry")
            stages = label(r["stages"], len(r["chunks"]))
            match(forecast["stages"], stages)
            timing[w] = {boundary: [sum(z) for z in zip(*(s["samples_us"] for s in stages
                if boundary == "forward_mha" or mla.core_stage(s)), strict=True)] for boundary in BOUNDARIES}
            values.append(dict(shape=case["geometry"], workspace=int(w), chunks=len(r["chunks"]),
                               actual_us={k: median(v) for k, v in timing[w].items()}, predicted_us=forecast["boundary_us"]))
        a, b = case["predictions"]
        for boundary in BOUNDARIES:
            pairs.append(dict(shape=case["geometry"], boundary=boundary, before=int(a), after=int(b), **compare(
                timing[a][boundary], timing[b][boundary], {"resource": case["predictions"][a]["boundary_us"][boundary]},
                {"resource": case["predictions"][b]["boundary_us"][boundary]})))
    if next(observed, None) is not None:
        raise ValueError("extra workspace observations")
    return values, pairs


def score(lock, first, history, controlled, out):
    f, a, b, c = map(verified, (lock, first, history, controlled))
    hw = load_resource()
    if (any(x["forecast_id"] != f["id"] for x in (a, b, c)) or not matches_source(f, sha(mla.__file__))
        or f["hardware_id"] != hw["id"]):
        raise ValueError("worker observations do not match the resource model freeze")
    rows, stages = worker_results(f, a["rows"] + b["rows"], hw)
    workload, pairs = workspace_results(f, c)
    direction = {k: direction_summary([p for p in pairs if p["boundary"] == k], "resource") for k in BOUNDARIES}
    simulations, released = {}, {}
    for phase in PHASES:
        peers = [r for r in rows if r["case"]["phase"] == phase]
        simulations[phase] = {}
        released[phase] = []
        for k in (*BOUNDARIES, "kv_update"):
            by_model = simulations[phase][k] = {m: metrics([r[m][k] for r in peers], [r["measured"][k] for r in peers])
                                                for m in ("resource", "legacy") if k in peers[0].get(m, {})}
            perf = by_model["resource"]["ape_pct"]
            if (k in BOUNDARIES and len(peers) == 24 and perf["p50"] < 15 and perf["p90"] < 30
                and (phase == "prefill" or direction[k]["passed"])):
                released[phase].append(k)
    doc = dict(forecast_id=f["id"], first_id=a["id"], history_id=b["id"], controls_id=c["id"], rows=rows,
               metrics=simulations, stages=stages, workspace_direction=direction, workspace=workload,
               workspace_pairs=pairs, verified_boundaries=released)
    persist(out, dict(doc, id=digest(doc)))


def publish(lock, report, out):
    f, s = map(verified, (lock, report))
    if s["forecast_id"] != f["id"] or f["source_sha256"] != sha(mla.__file__) or not any(s["verified_boundaries"].values()):
        raise ValueError("expanded MLA needs at least one verified native timing boundary")
    profile = {k: v for k, v in f["profile"].items() if k != "id"}
    profile["verified_boundaries"] = s["verified_boundaries"]
    profile["provenance"] = dict(profile["provenance"], worker_validation=s["id"])
    persist(out, dict(profile, id=digest(profile)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, fields in {"freeze": ("candidate", "first", "history", "pilot", "out"),
        "native": ("lock", "work", "out"), "controls": ("lock", "out"),
        "score": ("lock", "first", "history", "controls", "out"), "publish": ("lock", "report", "out")}.items():
        command = sub.add_parser(action)
        for field in fields:
            command.add_argument(field, type=Path)
        if action == "native":
            command.add_argument("--phase", choices=PHASES, required=True)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.candidate, a.first, a.history, a.pilot, a.out)
    elif a.action == "native":
        collect_frozen(a.lock, a.work, a.out, a.phase)
    elif a.action == "controls":
        controls(a.lock, a.out)
    elif a.action == "score":
        score(a.lock, a.first, a.history, a.controls, a.out)
    else:
        publish(a.lock, a.report, a.out)
