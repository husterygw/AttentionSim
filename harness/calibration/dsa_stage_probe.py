"""Qualify native-like DSA stage timestamps and calibrate a K-ready dependency."""

import argparse
import csv
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa.geometry import HEADS, QK, TILE, VALUE
from attention_sim.paths.dsa.execute import execute_sparse, load_sparse_profile
from attention_sim.paths.dsa.gather_layout import ORDERINGS, locality
from attention_sim.hardware.resource import load_resource
from harness.native import persist, sha
from harness.validation.dsa_resource import control_ids, direction


def raw(path):
    doc = json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())
    if doc["id"] != digest({k: v for k, v in doc.items() if k != "id"}):
        raise ValueError("invalid FlashMLA probe digest")
    return doc


def counter_summary(source, log):
    keys = [line.split()[1:] for line in log.read_text().splitlines() if line.startswith("counter ")]
    with source.open() as src:
        values = [row for row in csv.DictReader(line for line in src if line.startswith('"')) if row["ID"]]
    results = []
    for key, value in zip(keys, values, strict=True):
        n, k, private = map(int, key[:3])
        order, variant, uuid = key[3:]
        grid = int(value["Grid Size"].split(",")[0].strip(" ("))
        flops = int(value["sm__ops_path_tensor_src_bf16_dst_fp32.sum"])
        expected = n * ((k+TILE-1)//TILE)*TILE * 2*HEADS*(QK+VALUE)
        if grid != 2*n or flops != expected:
            raise ValueError((key, "unexpected native dispatch or Tensor FLOP count"))
        props = {name: int(value["launch__"+name]) for name in (
            "registers_per_thread", "shared_mem_per_block_dynamic", "cluster_max_active", "cluster_size",
        ) if ("launch__"+name) in value and value["launch__"+name].isdecimal()}
        results.append(dict(rows=n, length=k, private=bool(private), order=order, variant=variant,
                            gpu_uuid=uuid, grid_ctas=grid, tensor_flops=flops, launch=props))
    if len(results) != 24:
        raise ValueError("not all native and detached NCU contrasts were captured")
    paired = {}
    for row in results:
        key = (row["rows"], row["length"], row["private"], row["order"])
        paired.setdefault(key, {})[row["variant"]] = row["launch"]
    for key, variants in paired.items():
        fields = ("cluster_size", "cluster_max_active", "shared_mem_per_block_dynamic")
        for field in fields:
            known = {props[field] for props in variants.values() if field in props}
            if len(known) > 1:
                raise ValueError((key, field, "diagnostic build changed resource capacity"))
    doc = dict(rows=results, profiler_csv_sha256=sha(source), profiler_order_sha256=sha(log))
    return dict(doc, id=digest(doc))


def waits(case, ordering, row, tiles=slice(None)):
    records = [r for sample in case["phase_records"][ordering] for r in sample["sampled"] if r["row"] == row]
    totals = [tuple(sum(max(0, tile[i]-r["empty_ns"]) for tile in r["waits_ns"][tiles])/1000
                    for i in range(6)) for r in records]
    return tuple(median(item[i] for item in totals) for i in range(6))


def effects(case, order, row):
    before, after = (waits(case, name, row) for name in ("ordered", order))
    delta = [b-a for a, b in zip(before, after, strict=True)]
    return dict(k=delta[0]+delta[2], score_slot=delta[1], softmax=delta[3], v=delta[4]+delta[5])


def qualified(case, order):
    s = case["samples_us"]
    d = {name: median(t[order])-median(t["ordered"]) for name, t in s.items()}
    timing = direction(s["native"]["ordered"], s["native"][order], d)
    # A uniform offset is recorded, but comparable paired changes must remain
    # within one quarter of the native change or the sample jitter floor.
    delta = timing["measured_delta_us"]
    jitter = max(median(abs(t-median(samples)) for t in samples) for samples in s["native"].values())
    tolerance = max(.35, 3*jitter, .25*abs(delta))
    valid = all(abs(d[v]-delta) <= tolerance and (d[v] > 0) == (delta > 0)
                for v in ("clean", "rows", "marked"))
    return timing, valid, tolerance


def analyze(measurement, counter_data):
    entries = []
    for case in measurement["rows"]:
        row = case["selected_rows"][0]
        for order in ORDERINGS[1:]:
            timing, aligned, limit = qualified(case, order)
            work = effects(case, order, row) if aligned else None
            stages = {}
            if aligned:
                for name, part in (("first", slice(0,1)), ("steady", slice(1,-1)), ("last", slice(-1,None))):
                    a, b = (waits(case, variant, row, part) for variant in ("ordered", order))
                    stages[name] = dict(zip(measurement["fields"], (y-x for x, y in zip(a, b, strict=True)), strict=True))
            entries.append(dict(rows=case["rows"], length=case["length"], private=case["private"], order=order,
                                ordered_critical_row=row, paired_valid=aligned, allowed_delta_error_us=limit,
                                wait_delta_us=work, wait_delta_by_tile_us=stages, **timing))
    causal = [r for r in entries if r["paired_valid"] and r["private"] and r["measured_direction"] > 0]
    k_leads = [r for r in causal if max(r["wait_delta_us"], key=r["wait_delta_us"].get) == "k" and r["wait_delta_us"]["k"] > 0]
    counts = dict(qualified_private_slowdowns=len(causal), k_largest_wait=len(k_leads),
                  independent_geometries=len({(r["rows"], r["length"]) for r in k_leads}))
    doc = dict(probe_id=measurement["id"], counter_id=counter_data["id"], evidence=counts, pairs=entries)
    return dict(doc, id=digest(doc))


def proxy_waits(case, order, hardware, baseline):
    n, k = case["rows"], case["length"]
    ids = control_ids(dict(lengths=[k]*n, private=case["private"], shuffled=False, order=order))
    result = execute_sparse(ids, hardware, baseline, trace=True)
    prefix = baseline["services"]["hbm_prefix_fraction"]
    proxy = dict.fromkeys(case["selected_rows"], 0.)
    for event in result["trace"]:
        row = event["row"]
        if row in proxy and event["stage"] == "hbm_fill_prefix":
            tile = event["tile"]
            scatter = max(locality(ids[row][tile*TILE:(tile+1)*TILE]))
            proxy[row] += (event["end_us"]-event["start_us"])*scatter/prefix
    return proxy


def fit(calibrations, evidence, hardware, baseline):
    summary = evidence["evidence"]
    if summary["independent_geometries"] < 3 or summary["k_largest_wait"] != summary["qualified_private_slowdowns"]:
        return None
    observations = []
    for case in (row for run in calibrations for row in run["rows"]):
        if not case["private"]:
            continue
        a = proxy_waits(case, "ordered", hardware, baseline)
        for order in ORDERINGS[1:]:
            timing, aligned, _ = qualified(case, order)
            if not aligned or timing["measured_direction"] <= 0:
                continue
            b = proxy_waits(case, order, hardware, baseline)
            for row in case["selected_rows"]:
                work = effects(case, order, row)["k"]
                model = b[row]-a[row]
                if model > 0:
                    observations.append(dict(rows=case["rows"], length=case["length"], order=order,
                                             row=row, k_wait_delta_us=work, hbm_exposure_delta_us=model))
    if len({(row["rows"], row["length"]) for row in observations}) < 3:
        return None
    coefficient = median(row["k_wait_delta_us"]/row["hbm_exposure_delta_us"] for row in observations)
    if not 0. < coefficient <= 1.:
        return None
    doc = {k: v for k, v in baseline.items() if k != "id"}
    doc.update(layout_model="gather4_k_ready", services=dict(baseline["services"], hbm_scatter_extra=coefficient),
               provenance=dict(baseline["provenance"], phase_diagnosis=evidence["id"],
                               phase_calibration=[run["id"] for run in calibrations],
                               fitted_waits=observations, baseline_layout=baseline["id"]))
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("diagnosis", "calibration", "counter_csv", "counter_log", "raw_dir", "report_dir"):
        p.add_argument(field, type=Path)
    p.add_argument("--private-calibration", type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    counters = counter_summary(args.counter_csv, args.counter_log)
    analysis = analyze(raw(args.diagnosis), counters)
    for path, document in ((args.raw_dir/"stage_counters.json", counters), (args.report_dir/"attribution.json", analysis)):
        if path.exists():
            if raw(path) != document:
                raise ValueError(f"existing immutable evidence is different: {path}")
        else:
            persist(path, document)
    hw = load_resource()
    calibrations = [raw(args.calibration)]
    if args.private_calibration is not None:
        calibrations.append(raw(args.private_calibration))
    candidate = fit(calibrations, analysis, hw, load_sparse_profile(hw, args.baseline))
    if candidate is not None:
        persist(args.report_dir/"candidate.json", candidate)
