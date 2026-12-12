"""Build a small DSA indexer resource profile from isolated B200 operations."""

import argparse
import csv
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
import re
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa import decode_indexer as model
from attention_sim.hardware.resource import load_resource, stream_rate
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def selection_name(name):
    if "cooperative_topk" in name:
        return "cooperative"
    if "FilteredTopK" in name:
        return "filtered"
    if "sampled_topk" in name:
        return "sampled"
    raise ValueError(f"unknown native selection kernel {name}")


def counter_stages(csv_path, log):
    labels = [line.split()[1:] for line in log.read_text().splitlines() if line.startswith("counter ")]
    groups = []
    with csv_path.open() as src:
        rows = csv.DictReader(line for line in src if line.startswith('"'))
        for row in rows:
            if not row["ID"]:
                continue
            name = row["Kernel Name"]
            numbers = [int(row[k].replace(",", "")) for k in ("dram__bytes_read.sum", "dram__bytes_write.sum",
                       "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum", "sm__ops_path_tensor_src_fp4_fp6_fp8_dst_fp32.sum")]
            rd, wr, hits, stores, tensor = numbers
            stage = dict(kernel=name, grid=[int(x) for x in re.findall(r"\d+", row["Grid Size"])],
                         dram_read=rd, dram_write=wr, l2_read=32 * hits, l2_write=32 * stores, tensor_flops=tensor)
            if "sm100_paged_mqa_logits" in name:
                groups.append([stage])
            else:
                selection_name(name)
                groups[-1].append(stage)
    if not groups or not labels or len(labels) % len(groups):
        raise ValueError("counter profiling and case markers do not agree")
    sequence = labels[:len(groups)]
    if sequence * (len(labels) // len(groups)) != labels or len({label[-1] for label in sequence}) != 1:
        raise ValueError("application replay changed case order or device")
    return [dict(shape=[int(b), int(n)], cache=state, uuid=gpu, stages=stages)
            for (b, n, state, gpu), stages in zip(sequence, groups, strict=True)]


def counter_report(paths):
    rows = [row for c, log in paths for row in counter_stages(c, log)]
    if len({(tuple(r["shape"]), r["cache"]) for r in rows}) != len(rows):
        raise ValueError("duplicate counter observation")
    evidence = dict(rows=rows, sources=[dict(csv=sha(c), markers=sha(log)) for c, log in paths])
    return dict(evidence, id=digest(evidence))


def checked_counters(evidence, sm):
    counters = defaultdict(dict)
    for row in evidence["rows"]:
        b, n = row["shape"]
        state, stages = row["cache"], row["stages"]
        geometry = model.scan_geometry(b, n, sm)
        if (len(stages) != (2 if state == "warm" else 1) or stages[0]["grid"] != geometry["scan_grid"] or
                stages[0]["tensor_flops"] != geometry["issued_tensor_flops"]):
            raise ValueError(f"paged MQA launch or issued Tensor work differs at {(b, n, state)}")
        if state == "warm" and (selection_name(stages[1]["kernel"]) != model.selection_route(b, n)[1] or
                                stages[1]["grid"] != model.selection_launch(b, n)[0]):
            raise ValueError(f"Top-K launch differs at {(b, n)}")
        counters[b, n][state] = stages
    return counters


def scan_service_terms(hardware, measured, b, n, state):
    qty = model.scan_geometry(b, n, hardware["inventory"]["sm_count"])
    payload = model.scan_payload(b, n, qty)
    fraction = model.cache_miss_fraction(payload, hardware, measured, state)
    byte_terms = model.scan_traffic(payload, fraction, measured)
    active = qty["active_scan_ctas"]
    return (qty["max_splits_per_cta"] - 1,
            byte_terms["scan_l2_bytes"] / stream_rate(hardware, "l2", model.PAGE_BYTES, active),
            byte_terms["scan_hbm_bytes"] / stream_rate(hardware, "hbm", model.PAGE_BYTES, active), fraction)


def fit_warm_service(hardware, rows, measured):
    entries = [(*scan_service_terms(hardware, measured, b, n, "warm"), timing["scan"]) for b, n, timing in rows]
    splits, l2, hbm, fraction, actual = np.array(entries).T
    early = fraction * measured.get("cold_first_split_us", 0.)
    weight = actual ** -2
    best_error = float("inf")
    for step, exposed, hbm_ratio in product(np.arange(.05, .351, .025), np.arange(.35, 1.001, .025), np.arange(.9, 1.151, .025)):
        body = early + np.maximum.reduce([step * splits, exposed * l2, hbm / hbm_ratio])
        start = np.average(actual - body, weights=weight)
        if not 2. <= start <= 5.:
            continue
        error = np.average((start + body - actual) ** 2, weights=weight)
        if error < best_error:
            best_error = error
            measured.update(launch_us=float(start), split_service_us=float(step), l2_exposed_fraction=float(exposed),
                            hbm_rate_ratio=float(hbm_ratio))
    if not np.isfinite(best_error):
        raise ValueError("DSA scan service fit fell outside the timing domain")


def fit_scan(hardware, rows, counters, readiness):
    sm = hardware["inventory"]["sm_count"]
    capacity = hardware["inventory"]["l2_bytes"]
    miss_amplification, logit_sectors, warm_misses = [], [], []
    for (b, n), states in counters.items():
        warm = states["warm"][0]
        payload = model.scan_payload(b, n, model.scan_geometry(b, n, sm))
        unique = payload["unique_index_cache_bytes"]
        footprint = (unique + payload["logits_valid_bytes"]) / capacity
        warm_misses.append((footprint, min(1., warm["dram_read"] / unique)))
        if n >= 8192:
            logit_sectors.append(warm["l2_write"] / payload["logits_tile_bytes"])
        if "cold" in states:
            cold = states["cold"][0]
            if cold["dram_read"] - warm["dram_read"] > unique / 2:
                miss_amplification.append((cold["l2_read"] - warm["l2_read"]) / (cold["dram_read"] - warm["dram_read"]))

    x, miss = np.array(warm_misses).T
    interval = min(product(np.arange(.50, .81, .025), np.arange(.825, 1.026, .025)),
                   key=lambda ends: np.mean((np.clip((x - ends[0]) / (ends[1] - ends[0]), 0, 1) - miss) ** 2))
    measured = dict(l2_miss_extra=median(miss_amplification), logit_sector_factor=median(logit_sectors),
                    l2_fill_transition=list(map(float, interval)))
    fit_warm_service(hardware, rows, measured)
    residuals = []
    for row in readiness["rows"]:
        b, n = row["shape"]
        if row["launch"]["grid"] != [sm, 1, 1] or "sm100_paged_mqa_logits" not in row["kernel"]:
            raise ValueError("first-read probe changed the scan dispatch")
        predicted = []
        fractions = []
        for state in ("warm", "cold"):
            depth, l2, hbm, fraction = scan_service_terms(hardware, measured, b, n, state)
            predicted.append(max(depth * measured["split_service_us"], l2 * measured["l2_exposed_fraction"],
                                 hbm / measured["hbm_rate_ratio"]))
            fractions.append(fraction)
        fraction_delta = fractions[1] - fractions[0]
        if fraction_delta > .5:
            residuals.append((median(row["cold"]) - median(row["warm"]) - (predicted[1] - predicted[0])) / fraction_delta)
    measured["cold_first_split_us"] = max(0., median(residuals))
    fit_warm_service(hardware, rows, measured)
    return measured


def nonnegative_fit(x, y):
    """Small exact active-set search with relative residual weighting."""
    scale = y[:, None]
    design = x / scale
    target = np.ones(len(y))
    best_error, best = float("inf"), None
    for size in range(1, design.shape[1] + 1):
        for columns in combinations(range(design.shape[1]), size):
            part = design[:, columns]
            solution = np.linalg.lstsq(part, target, rcond=None)[0]
            if np.any(solution < 0):
                continue
            error = np.mean((part @ solution - target) ** 2)
            if error < best_error:
                best_error = error
                best = np.zeros(design.shape[1])
                best[list(columns)] = solution
    if best is None:
        raise ValueError("no positive Top-K service fit")
    return best.tolist()


def fit_selection(hardware, rows, counters):
    reads, out, extra = defaultdict(list), defaultdict(list), []
    for (b, n), states in counters.items():
        select = states["warm"][1]
        _, leaf = model.selection_route(b, n)
        short_regime = n <= (16384 if leaf == "cooperative" else 32768)
        if n > model.TOPK:
            key = "filtered_long" if leaf == "filtered" and not short_regime else leaf
            reads[key].append(select["l2_read"] / (b * n * 4))
        if leaf != "cooperative" or short_regime:
            out[leaf].append(select["l2_write"] / (b * model.TOPK * 4))
        elif n > 16384:
            _, cluster = model.selection_launch(b, n)
            extra.append((b, cluster, select["l2_write"]))
    profiles = {}
    for leaf in ("cooperative", "filtered", "sampled"):
        p = dict(read_factor=median(reads[leaf]), output_sector_factor=median(out[leaf]))
        if leaf == "filtered":
            p["read_factor_long"] = median(reads["filtered_long"])
        if leaf == "cooperative":
            p["partial_workspace_bytes_per_cta"] = median(
                (wr - b * model.TOPK * 4 * p["output_sector_factor"]) / (b * cluster) for b, cluster, wr in extra)
        design, timing = [], []
        for b, n, time in rows:
            if model.selection_route(b, n)[1] != leaf:
                continue
            features, rate, traffic = model.selection_features(b, n, hardware, p)
            design.append((*features, traffic["topk_l2_bytes"] / rate))
            timing.append(time["topk"])
        if leaf == "sampled":
            coefficients = [median(t - f[-1] for f, t in zip(design, timing, strict=True)), 1.]
        else:
            coefficients = nonnegative_fit(np.array(design), np.array(timing))
        p.update(service_us=coefficients[:-1], l2_exposed_ratio=coefficients[-1])
        profiles[leaf] = p
    return profiles


def build(probes, dispatch, evidence, worker, hardware, *, readiness, geometry):
    sm = hardware["inventory"]["sm_count"]
    counters = checked_counters(evidence, sm)
    series = defaultdict(lambda: defaultdict(list))
    for row in probes["rows"] + dispatch["rows"]:
        b, n = row["shape"]
        if (row["route"], row["logits_stride"], row["schedule_shape"]) != (model.selection_route(b, n)[0], model.CAPACITY, [sm + 1, 2]):
            raise ValueError("detached indexer contract changed")
        if "launch" in row:
            kernel, = row["launch"]
            if (selection_name(kernel["kernel"]), kernel["launch"]["grid"]) != (model.selection_route(b, n)[1], model.selection_launch(b, n)[0]):
                raise ValueError("unrecognized native selector launch")
        for stage, samples in row["samples_us"].items():
            series[b, n][stage].append(median(samples))
    rows = [(b, n, {k: median(a) for k, a in m.items()}) for (b, n), m in sorted(series.items())]
    if set(counters) - series.keys() or worker["vllm"] != "0.32.0" or not worker["rows"]:
        raise ValueError("missing independent evidence")
    if (readiness["protocol"] != "same_graph_read_evict_abba" or geometry["protocol"] != "cooperative_cluster_geometry" or
        any(tuple(r["shape"]) in series for r in readiness["rows"])):
        raise ValueError("expected an independent readiness and launch survey")
    for r in geometry["rows"]:
        if selection_name(r["kernel"]) != "cooperative" or r["launch"]["grid"] != model.selection_launch(*r["shape"])[0]:
            raise ValueError(f"unsupported cooperative launch for {r['shape']}")
    doc = dict(kind="b200_dsa_indexer_decode", base_id=hardware["id"], scan=fit_scan(hardware, rows, counters, readiness),
               selection=fit_selection(hardware, rows, counters), provenance=dict(
                   isolated_timing=probes["id"], selector_dispatch=dispatch["id"], ncu=evidence["id"], worker_pilot=worker["id"],
                   readiness=readiness["id"], cooperative_geometry=geometry["id"]))
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    c = sub.add_parser("counters")
    for name in ("csv", "log", "dispatch_csv", "dispatch_log", "out"):
        c.add_argument(name, type=Path)
    b = sub.add_parser("build")
    for name in ("probes", "dispatch", "counters", "worker", "out"):
        b.add_argument(name, type=Path)
    b.add_argument("--readiness", type=Path, required=True)
    b.add_argument("--geometry", type=Path, required=True)
    args = p.parse_args()
    artifact = (counter_report(((args.csv, args.log), (args.dispatch_csv, args.dispatch_log))) if args.action == "counters"
                else build(*(verified(path) for path in (args.probes, args.dispatch, args.counters, args.worker)), load_resource(),
                           readiness=verified(args.readiness), geometry=verified(args.geometry)))
    persist(args.out, artifact)
