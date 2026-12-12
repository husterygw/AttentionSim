"""Freeze and gate B200 V4.0 SWA/HCA prepared decode against local CUDA graphs."""

import argparse
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4.prepared_decode import predict as legacy_predict
from attention_sim.paths.deepseek_v4 import decode as model
from attention_sim.hardware.resource import load_resource
from harness.native import persist, sha
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles, require_b200
from harness.validation.mla_eval import verified
from harness.validation.v4_decode import OBS as PREVIOUS, SUITE, spec
from harness.validation.worker_paged_decode import compare, direction_summary


PANEL = {
    "swa": ((1, 63), (1, 123), (2, 64), (4, 127), (8, 129), (8, 509), (16, 1536), (32, 8001),
            (64, 65), (128, 4461), (0, (4, 65, 6387)), (0, (17, 63, 64, 120, 128, 127, 992))),
    "hca_direct": ((1, 130), (1, 15439), (1, 65661), (2, 127), (4, 255), (8, 9216), (16, 6145),
                   (32, 12389), (64, 12081), (128, 5363), (0, (4, 126, 128, 254, 255, 642)),
                   (0, (1083, 16657, 32433, 62107))),
    "hca_split": ((1, 65667), (1, 131075), (1, 524279), (1, 1048574), (2, 196609), (4, 131061),
                  (8, 66569), (16, 92679), (64, 84627), (128, 65817),
                  (0, (129, 65664, 32000)), (0, (72047, 262151, 51, 481, 130107, 65661, 1017))),
}
CACHE = (("swa", 1, 17), ("swa", 4, 262), ("swa", 32, 639), ("swa", 128, 3079),
         ("hca", 2, 1881), ("hca", 8, 48803), ("hca", 1, 123679), ("hca", 12, 150619), ("hca", 80, 66643))
SPLIT = ((1, 389), (2, 7997), (1, 65177), (4, 61777), (16, 61311), (64, 51201), (128, 15137), (128, 64173))


def references(archive):
    import pyarrow.parquet as pq

    signature = json.loads(SUITE.read_text())
    if sha(archive) != signature["source_sha256"]:
        raise ValueError("archive differs from the existing B200 shape source")
    table = pq.read_table(archive, columns=signature["shape_columns"])
    anchors = [dict(row=i, batch=r["batch_size"], past=r["step"]) for i, r in enumerate(table.to_pylist())
               if (r["isl"], r["tp_size"], r["local_num_heads"], r["compress_ratio"], r["kernel_source"])
               == (1, 1, 64, 128, model.BACKEND)]
    body = dict(source=archive.name, source_sha256=signature["source_sha256"], rows=anchors)
    return dict(body, id=digest(body))


def anchor(anchors, batch, past):
    return min(anchors, key=lambda r: (abs(batch - r["batch"]), abs(past - r["past"]), r["row"]))


def cohort(calibration, anchors):
    used = {(r["variant"], tuple(r["past"])) for r in
            calibration["rows"] + json.loads(PREVIOUS.read_text())["rows"]}
    rows = []
    for route, shapes in PANEL.items():
        variant = "swa" if route == "swa" else "hca"
        for i, (batch, length) in enumerate(shapes):
            past = (length,) * batch if batch else length
            source = anchor(anchors, len(past), max(past))
            rows.append(dict(id=f"{route}-{i:02}", cohort="holdout", variant=variant, past=list(past), cache="hot",
                             route=route, anchor=source))
    for i, (variant, b, n) in enumerate(CACHE):
        for state in ("hot", "cold"):
            rows.append(dict(id=f"cache-{i:02}-{state}", cohort="cache", variant=variant, past=[n] * b, cache=state))
    for i, (b, n) in enumerate(SPLIT):
        for width in (512, 1024):
            rows.append(dict(id=f"split-{i:02}-{width}", cohort="split", variant="hca", past=[n] * b,
                             cache="hot", probe_width=width))
    for r in rows:
        if (r["variant"], tuple(r["past"])) in used:
            raise ValueError(f"holdout/control overlaps previous measurements: {r['id']}")
    return rows


def freeze(candidate, probes, catalog):
    hw = load_resource()
    profile = model.load_decode_profile(hw, candidate)
    shapes = verified(catalog)
    rows = cohort(verified(probes), shapes["rows"])
    for r in rows:
        variant, past = r["variant"], r["past"]
        forecast = model.estimate(model.Decode(variant, tuple(past), r["cache"]), hw, profile,
                                  probe_width=r.get("probe_width"))
        if r["cohort"] == "holdout":
            if r["route"] != forecast["route"]:
                raise ValueError(f"wrong route for {r['id']}")
            old = legacy_predict(spec(variant, past))
            r["legacy"] = dict(total=old["latency_us"], main=old["service_us"]["sparse_attention"],
                               combine=old["service_us"]["combine"])
        r["resource"] = dict(total=forecast["latency_us"], **forecast["service_us"])
        r["splits"] = forecast["geometry"]["splits"]
        r["launch"] = forecast["launch"]
    body = dict(profile=profile, source_sha256=sha(model.__file__), catalog_id=shapes["id"], rows=rows)
    return dict(body, id=digest(body))


def verify_window(case, past):
    import torch
    from vllm.v1.attention.backends.mla.sparse_swa import _COMPUTE_SWA_INDICES_AND_LENS_KERNEL

    b = len(past)
    table = case.window_table.new_full((b, max(past) // 64 + 1), -1)
    for i, n in enumerate(past):
        first, last = max(0, n + 1 - 128) // 64, n // 64
        table[i, first:last + 1] = case.window_table[i, :last - first + 1]
    swa = case.swa
    ids, lens = torch.empty_like(swa.decode_swa_indices), torch.empty_like(swa.decode_swa_lens)
    seq = torch.tensor(past, dtype=torch.int32, device="cuda") + 1
    starts = torch.arange(b + 1, dtype=torch.int32, device="cuda")
    _COMPUTE_SWA_INDICES_AND_LENS_KERNEL(ids, lens, 128, 128, lens, lens, starts, seq, starts[:-1],
                                        swa.is_valid_token, table, 64, torch.zeros_like(seq), num_tokens=b, token_offset=0)
    torch.testing.assert_close(ids, swa.decode_swa_indices)
    torch.testing.assert_close(lens, swa.decode_swa_lens)


def collect(lock):
    import torch
    from harness.collect.graph_time import sample
    from microbench.v4_decode_resource import fixture, split_counts, timed

    doc = verified(lock)
    metadata = require_b200()
    rows = []
    with torch.inference_mode():
        eviction = torch.ones(2 * load_resource()["inventory"]["l2_bytes"] // 4, device="cuda", dtype=torch.float32)
        for i, r in enumerate(doc["rows"]):
            cohort = r["cohort"]
            seed = 71519 + (i if cohort == "holdout" else i // 2)
            case = fixture(r["variant"], r["past"], seed, probe_width=r.get("probe_width"))
            verify_window(case, r["past"])
            error = case.verify()
            event_us = sample(case.run) if cohort == "holdout" else None
            stages = timed(case, eviction if r["cache"] == "cold" else None)
            for key, stage in stages.items():
                stage["kernel"] = stage["kernel"].split("<", 1)[0]
            rows.append(dict(id=r["id"], splits=split_counts(case), max_abs=error, stages=stages, event_us=event_us))
            print(r["id"], round(median(event_us) if event_us else stages["main"]["us"], 3), flush=True)
    body = dict(metadata, protocol="local_warm_graph_events_and_matched_activity", frozen_id=doc["id"], rows=rows)
    return dict(body, id=digest(body))


def check_worker(pilots, edges):
    coverage = set()
    for doc in pilots:
        variant = doc["variant"]
        coverage.add(variant)
        swa = doc["layout"]["model.layers.0.attn.swa_cache"]
        if ((swa["shape"][1:], swa["logical_page_tokens"], swa["bytes_per_page"], swa["strides"][0], swa["dtype"])
                != ([64, 584], 64, model.WINDOW_PAGE, model.WORKER_STRIDES[variant][0], "torch.uint8")):
            raise ValueError("worker SWA layout differs from prepared pages")
        if variant == "hca":
            comp = doc["layout"]["model.layers.0.attn"]
            if ((comp["shape"][1:], comp["logical_page_tokens"], comp["bytes_per_page"], comp["strides"][0],
                 comp["tokens_per_state"], comp["backend"], comp["dtype"])
                    != ([2, 584], 256, model.COMPRESSED_PAGE, model.WORKER_STRIDES[variant][1], 128, model.BACKEND, "torch.uint8")):
                raise ValueError("worker HCA layout differs from prepared pages")
        for r in doc["rows"]:
            b, p = r["batch"], r["past"]
            work = model.geometry(model.Decode(variant, (p,) * b), 148)
            if r["schedule"] != [0, 0, b, b] or r["graph_launches"] < 1:
                raise ValueError("worker trace is not the intended decode graph")
            mains = [k["launch"]["grid"] for k in r["kernels"] if "head64::flash_fwd_splitkv" in k["kernel"]]
            combines = [k["launch"]["grid"] for k in r["kernels"] if "combine" in k["kernel"]]
            expected = list(work.main_grid(148))
            if variant == "swa":
                if mains != [expected] or combines or r["compressed"] is not None:
                    raise ValueError("wrong SWA worker dispatch")
            else:
                if r["compressed"]["lengths"][:b] != list(work.compressed):
                    raise ValueError("worker HCA commit boundary differs from prepared geometry")
                if r["compressed"]["width"] != work.widths[1]:
                    raise ValueError("worker short HCA width differs from prepared geometry")
                if len(mains) != 3 or mains[0] != expected or combines:
                    raise ValueError("wrong HCA worker dispatch")
    if coverage != {"swa", "hca"}:
        raise ValueError("worker route and commit pilot coverage is incomplete")
    for past, width, r in zip((65662, 65663), (512, 640), edges["rows"], strict=True):
        w = model.geometry(model.Decode("hca", (past,)), 148, probe_width=width)
        grids = {"main": list(w.main_grid(148))}
        if w.combine_grid:
            grids["combine"] = list(w.combine_grid)
        if ((r["past"], r["width"], r["index_stride"], r["entries"], r["splits"])
                != (past, width, width, w.compressed[0], list(w.splits))
                or {k: v["launch"]["grid"] for k, v in r["stages"].items()} != grids
                or not 0 <= r["max_abs"] <= .007
                or "head64::flash_fwd_splitkv" not in r["stages"]["main"]["kernel"]):
            raise ValueError("native HCA committed work or split-boundary launch differs")


def spans(stages):
    main = stages["main"]
    if "combine" not in stages:
        return main["samples_us"], [0.] * len(main["samples_us"])
    combine = stages["combine"]
    paired = zip(main["samples_us"], main["starts_us"], combine["samples_us"], combine["starts_us"], strict=True)
    totals, overlaps = [], []
    for dt, start, merge, release in paired:
        totals.append(max(start + dt, release + merge) - start)
        overlaps.append(max(0., start + dt - release))
    return totals, overlaps


def statistics(rows, stage, model_name):
    return percentiles(ape([r[model_name][stage] for r in rows], [r["actual"][stage] for r in rows]))


def score(lock, native, pilots, edges_file):
    frozen, observed = verified(lock), verified(native)
    worker = [verified(p) for p in pilots]
    edges = verified(edges_file)
    check_worker(worker, edges)
    if frozen["id"] != observed["frozen_id"] or not matches_source(frozen, sha(model.__file__)):
        raise ValueError("model or forecasts changed after the validation was frozen")
    holdout, controls = [], {}
    for f, r in zip(frozen["rows"], observed["rows"], strict=True):
        launch = {k: v["launch"]["grid"] for k, v in r["stages"].items()}
        blocks = {k: v["launch"]["block"] for k, v in r["stages"].items()}
        if (r["id"] != f["id"] or r["splits"] != f["splits"] or not 0 <= r["max_abs"] <= .007
                or launch != {k: v for k, v in f["launch"].items() if v is not None}
                or any(blocks[k] != [384 if k == "main" else 256, 1, 1] for k in blocks)
                or "head64::flash_fwd_splitkv" not in r["stages"]["main"]["kernel"]):
            raise ValueError(f"native dispatch, split counts, grid or numerical check differs: {f['id']}")
        activity, overlap = spans(r["stages"])
        actual = dict(total=r["event_us"] or activity, pdl_overlap=overlap,
                      **{k: v["samples_us"] for k, v in r["stages"].items()})
        item = dict(f, actual=actual, max_abs=r["max_abs"])
        if f["cohort"] == "holdout":
            holdout.append(item)
        else:
            controls[f["id"]] = item
    pairs = {}
    for kind, probe, labels in (("cache", CACHE, ("hot", "cold")), ("split", SPLIT, ("512", "1024"))):
        pairs[kind] = []
        for i in range(len(probe)):
            a, b = (controls[f"{kind}-{i:02}-{label}"] for label in labels)
            item = compare(a["actual"]["total"], b["actual"]["total"], {"resource": a["resource"]["total"]},
                           {"resource": b["resource"]["total"]})
            pairs[kind].append(dict(before=a["id"], after=b["id"], **item))
    direction = {kind: direction_summary(value, "resource") for kind, value in pairs.items()}
    metrics = {}
    for route in PANEL:
        rows = [r for r in holdout if r["route"] == route]
        stages = ("total", "main", "combine") if route == "hca_split" else ("total", "main")
        metrics[route] = dict(count=len(rows), **{name: {s: statistics(rows, s, name) for s in stages}
                                                  for name in ("legacy", "resource")})
    passed = [k for k, m in metrics.items() if m["count"] == 12 and m["resource"]["total"]["p50"] < 15
              and m["resource"]["total"]["p90"] < 30 and direction["cache"]["passed"]
              and (k != "hca_split" or direction["split"]["passed"])]
    body = dict(frozen_id=frozen["id"], measurement_id=observed["id"], worker_ids=[p["id"] for p in worker],
                prepared_edge_id=edges["id"],
                metrics=metrics, interventions=direction, verified_routes=passed,
                max_abs=max(r["max_abs"] for r in observed["rows"]), pairs=pairs, holdout=holdout)
    return dict(body, id=digest(body))


def publish(lock, results):
    frozen, scored = verified(lock), verified(results)
    if frozen["id"] != scored["frozen_id"] or not scored["verified_routes"]:
        raise ValueError("no passing V4.0 resource result for these forecasts")
    body = {k: v for k, v in frozen["profile"].items() if k != "id"}
    body.update(verified_routes=scored["verified_routes"], validation_id=scored["id"])
    return dict(body, id=digest(body))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, args in (("catalog", ("archive",)), ("freeze", ("candidate", "probes", "catalog")),
                         ("collect", ("lock",)), ("score", ("lock", "native", "swa", "hca", "edges")),
                         ("publish", ("lock", "results"))):
        command = sub.add_parser(action)
        for arg in (*args, "out"):
            command.add_argument(arg, type=Path)
    a = parser.parse_args()
    actions = {"catalog": lambda: references(a.archive), "freeze": lambda: freeze(a.candidate, a.probes, a.catalog),
               "collect": lambda: collect(a.lock), "score": lambda: score(a.lock, a.native, (a.swa, a.hca), a.edges),
               "publish": lambda: publish(a.lock, a.results)}
    persist(a.out, actions[a.action]())
