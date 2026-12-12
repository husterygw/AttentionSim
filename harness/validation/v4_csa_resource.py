"""Compare frozen CSA prepared-core predictions with independent native CUDA graphs."""

import argparse
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4 import core_timing as legacy
from attention_sim.paths.deepseek_v4 import csa as model, decode as core
from attention_sim.hardware.resource import load_resource
from harness.calibration.v4_csa_resource import check_launch, check_worker
from harness.native import persist, sha
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import ape, percentiles, require_b200
from harness.validation.mla_eval import verified
from harness.validation.v4_decode import ROOT, spec as base_spec
from harness.validation.worker_paged_decode import compare, direction_summary

ARCHIVE_SHA = "71beb61fd5bedd6e4004a1a5742e4739ab57c5da455aa8ff4b9f078b0e37d998"
PANEL = {
    "below_topk": ((1, 1), (1, 4), (1, 64), (1, 126), (2, 128), (2, 512), (4, 1024), (8, 256),
                   (8, 1536), (16, 512), (32, 1536), (64, 256), (128, 1536), (128, 64),
                   (0, (2, 3, 64, 255, 2046)), (0, (1, 127, 128, 255, 513, 1022, 1023, 2045))),
    "full_topk": ((1, 2049), (1, 4096), (1, 65536), (1, 1048575), (2, 3072), (4, 3072), (8, 6144), (8, 32768),
                  (16, 4096), (32, 2048), (32, 10240), (64, 6144), (128, 4096), (128, 6144),
                  (0, (2047, 2049, 65536)), (0, (6001, 12289, 24701, 3993, 32703, 2077, 10281))),
}
CACHE = ((1, 113), (2, 504), (4, 1315), (8, 2527), (16, 9347), (32, 899), (64, 3207), (128, 1361))
LOCALITY = ((1, 12547), (2, 24593), (4, 16307), (8, 32921), (16, 63133), (32, 18109), (64, 48311), (128, 9971))


def catalog(archive):
    import pyarrow.parquet as pq

    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("expected the ops_simu B200 CSA generation archive")
    cols = ("batch_size", "isl", "tp_size", "num_heads", "step", "compress_ratio", "kernel_source")
    table = pq.read_table(archive, columns=list(cols))
    rows = [dict(row=i, batch=r["batch_size"], past=r["step"]) for i, r in enumerate(table.to_pylist())
            if (r["isl"], r["tp_size"], r["num_heads"], r["compress_ratio"], r["kernel_source"])
            == (1, 1, 64, 4, core.BACKEND) and r["batch_size"] <= 128]
    body = dict(source=archive.name, source_sha256=ARCHIVE_SHA, shape_columns=cols, archive_rows=table.num_rows, rows=rows)
    return dict(body, id=digest(body))


def earlier_cases():
    used = set()
    for name in ("csa_frozen.json", "core_timing_frozen.json"):
        raw = json.loads((ROOT / "reports/b200/v4" / name).read_text())
        for row in raw["cases"]:
            spec = row["spec"]
            if spec["variant"] == "csa" and all(r.get("query_tokens", 1) == 1 for r in spec["requests"]):
                used.add(tuple(r["past_tokens"] for r in spec["requests"]))
    return used


def panel(calibration, worker, anchors):
    used = earlier_cases()
    used.update(tuple(r["past"]) for k in ("rows", "locality") for r in calibration[k])
    used.update((r["past"],) * r["batch"] for r in worker["samples"])
    controls = {(p,) * b for b, p in (*CACHE, *LOCALITY)}
    if controls & used or len(controls) != len(CACHE) + len(LOCALITY):
        raise ValueError("CSA control shape overlaps its calibration or a previous panel")
    used.update(controls)
    rows = []
    for group, shapes in PANEL.items():
        saturated = group == "full_topk"
        for i, (b, hint) in enumerate(shapes):
            if b:
                n = next(hint + delta for delta in (0, -1, 1, -2, 2, -3, 3, -7, 7, -17, 17)
                         if (hint + delta,) * b not in used and 0 <= hint + delta < 1048576
                         and ((hint + delta + 1) // 4 >= model.TOPK) == saturated)
                past = (n,) * b
            else:
                past = hint
            if past in used or any(((n + 1) // 4 >= model.TOPK) != saturated for n in past):
                raise ValueError("invalid CSA holdout, duplicate shape or Top-K regime")
            used.add(past)
            anchor = min(anchors, key=lambda r: (abs(r["batch"] - len(past)), abs(r["past"] - max(past)), r["row"]))
            rows.append(dict(id=f"{group}-{i:02}", cohort="holdout", group=group, past=past, cache="hot", anchor=anchor,
                             selection="clustered" if saturated and i in (3, 9, 13, 15) else "implicit"))
    for kind, cases, variants in (("cache", CACHE, ("hot", "cold")), ("locality", LOCALITY, ("clustered", "scattered"))):
        for i, (b, p) in enumerate(cases):
            for state in variants:
                rows.append(dict(id=f"{kind}-{i:02}-{state}", cohort=kind, past=(p,) * b,
                                 cache=state if kind == "cache" else "hot",
                                 selection=state if kind == "locality" else "implicit"))
    return rows


def intent(row):
    spec = dict(base_spec("csa", row["past"]), cache=row["cache"], topk=model.TOPK)
    if row["selection"] != "implicit":
        for i, r in enumerate(spec["requests"]):
            r["selected_indices"] = model.private_selection(r["past_tokens"], i, clustered=row["selection"] == "clustered")
    return spec


def sources():
    return dict(model=sha(model.__file__), shared=sha(core.__file__), cohort=sha(__file__))


def freeze(candidate, probes, worker, archive_catalog):
    hw = load_resource()
    shared = core.load_decode_profile(hw)
    profile = model.load_csa_profile(hw, shared, candidate)
    catalogue, native, calibration = map(verified, (archive_catalog, worker, probes))
    if profile["provenance"]["probe_id"] != calibration["id"] or profile["provenance"]["worker_id"] != native["id"]:
        raise ValueError("candidate provenance differs from the CSA panel setup")
    rows = panel(calibration, native, catalogue["rows"])
    for row in rows:
        case = model.shape(intent(row))
        r = model.estimate(case, hw, shared, profile)
        row["resource"] = dict(total=r["latency_us"], **r["service_us"])
        row.update(launch=r["launch"], selected=r["geometry"]["compressed"],
                   selected_pages=r["geometry"]["selected_pages_per_request"],
                   issued_bf16_flops=r["traffic"]["issued_bf16_flops"])
        if row["cohort"] == "holdout":
            old = legacy.predict(dict(base_spec("csa", row["past"]), topk=model.TOPK))
            row["legacy"] = dict(total=old["latency_us"], map_indices=old["service_us"]["map_indices"],
                                 main=old["service_us"]["sparse_attention"])
    body = dict(profile=profile, sources=sources(), catalog_id=catalogue["id"], rows=rows)
    return dict(body, id=digest(body))


def collect(lock):
    import torch
    from harness.collect.graph_time import sample
    from harness.validation.v4_decode_resource import verify_window
    from microbench.v4_csa_resource import elapsed, fixture, timed

    meta = require_b200()
    frozen = verified(lock)
    if frozen["sources"] != sources():
        raise ValueError("CSA sources changed after the forecasts were frozen")
    rows, case, previous = [], None, None
    with torch.inference_mode():
        evict = torch.ones(2 * load_resource()["inventory"]["l2_bytes"] // 4, device="cuda", dtype=torch.float32)
        for i, r in enumerate(frozen["rows"]):
            setup = model.shape(intent(r))
            key = setup.decode.past, setup.indices
            if key != previous:
                seed = 80353 + (i if r["cohort"] == "holdout" else i // 2)
                case = fixture(r["past"], setup.indices, frozen["profile"]["layout"], seed)
                verify_window(case, r["past"])
                numeric = case.verify()
            previous = key
            graph_us = sample(case.run) if r["cohort"] == "holdout" else None
            stages = timed(case, evict.sum if r["cache"] == "cold" else None)
            check_launch(stages, len(r["past"]))
            metadata = case.sched.num_splits
            splits = metadata.diff().tolist() if metadata is not None else [1] * len(r["past"])
            rows.append(dict(id=r["id"], graph_us=graph_us, activity_us=elapsed(stages), stages=stages,
                             selected_counts=case.inputs[-1][2], splits=splits, max_abs=numeric))
            print(r["id"], round(median(graph_us or elapsed(stages)), 3), flush=True)
    body = dict(meta, frozen_id=frozen["id"], protocol="native_prepared_local_ids_cuda_graph", rows=rows)
    return dict(body, id=digest(body))


def statistics(rows, mode, stage):
    return percentiles(ape([r[mode][stage] for r in rows], [r["actual"][stage] for r in rows]))


def score(lock, native, worker):
    frozen, actual, audit = map(verified, (lock, native, worker))
    check_worker(audit)
    if (actual["frozen_id"] != frozen["id"] or not matches_source(frozen, sources())
            or audit["id"] != frozen["profile"]["provenance"]["worker_id"]):
        raise ValueError("CSA validation was not run with its frozen inputs")
    holdout, controls = [], {}
    for f, r in zip(frozen["rows"], actual["rows"], strict=True):
        check_launch(r["stages"], len(f["past"]))
        grids = {k: s["launch"]["grid"] for k, s in r["stages"].items()}
        if (r["id"] != f["id"] or r["selected_counts"] != f["selected"] or not 0 <= r["max_abs"] <= .007
                or r["splits"] != [1] * len(f["past"]) or grids != {k: v for k, v in f["launch"].items() if v is not None}):
            raise ValueError(f"wrong CSA work, launch or numeric check at {f['id']}")
        samples = dict(total=r["graph_us"] or r["activity_us"], **{k: v["samples_us"] for k, v in r["stages"].items()})
        record = dict(f, actual=samples, max_abs=r["max_abs"])
        if f["cohort"] == "holdout":
            holdout.append(record)
        else:
            controls[f["id"]] = record
    outcomes, pairs = {}, {}
    for kind, shapes, variants in (("cache", CACHE, ("hot", "cold")), ("locality", LOCALITY, ("clustered", "scattered"))):
        cohort = []
        for i in range(len(shapes)):
            a, b = (controls[f"{kind}-{i:02}-{state}"] for state in variants)
            result = compare(a["actual"]["total"], b["actual"]["total"],
                             {"resource": a["resource"]["total"]}, {"resource": b["resource"]["total"]})
            cohort.append(dict(before=a["id"], after=b["id"], before_pages=a["selected_pages"],
                               after_pages=b["selected_pages"], **result))
        pairs[kind] = cohort
        outcomes[kind] = direction_summary(cohort, "resource")
        # A null locality result warrants no fitted locality term or direction claim.
        if kind == "locality" and not outcomes[kind]["decisive"]:
            outcomes[kind].update(passed="locality_us_per_page" not in frozen["profile"], status="within_noise")
    metrics = {}
    for group in PANEL:
        rows = [r for r in holdout if r["group"] == group]
        metrics[group] = dict(count=len(rows), **{mode: {stage: statistics(rows, mode, stage)
                                                        for stage in ("total", "map_indices", "main")}
                                                   for mode in ("resource", "legacy")})
    passed = (all(r["count"] == 16 and r["resource"]["total"]["p50"] < 15 and r["resource"]["total"]["p90"] < 30
                  for r in metrics.values()) and all(g["passed"] for g in outcomes.values()))
    body = dict(frozen_id=frozen["id"], measurement_id=actual["id"], worker_id=audit["id"], verified=passed,
                metrics=metrics, interventions=outcomes, pairs=pairs, holdout=holdout,
                max_abs=max(r["max_abs"] for r in actual["rows"]))
    return dict(body, id=digest(body))


def publish(lock, score_path):
    frozen, scored = map(verified, (lock, score_path))
    if not scored["verified"] or scored["frozen_id"] != frozen["id"]:
        raise ValueError("CSA did not pass the prepared-core acceptance gate")
    body = {k: v for k, v in frozen["profile"].items() if k != "id"}
    body.update(verified=True, validation_id=scored["id"])
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, names in (("catalog", ("archive",)), ("freeze", ("candidate", "probes", "worker", "catalog")),
                          ("collect", ("lock",)), ("score", ("lock", "native", "worker")), ("publish", ("lock", "results"))):
        command = sub.add_parser(action)
        for name in (*names, "out"):
            command.add_argument(name, type=Path)
    a = p.parse_args()
    actions = {"catalog": lambda: catalog(a.archive), "freeze": lambda: freeze(a.candidate, a.probes, a.worker, a.catalog),
               "collect": lambda: collect(a.lock), "score": lambda: score(a.lock, a.native, a.worker),
               "publish": lambda: publish(a.lock, a.results)}
    persist(a.out, actions[a.action]())
