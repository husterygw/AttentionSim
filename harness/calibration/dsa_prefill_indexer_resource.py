"""Calibrate fixed DSA prefill services from native primitive timings and counters."""

import argparse
import csv
from itertools import product
from pathlib import Path
import re
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa import prefill_indexer_resource as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.dsa_indexer_resource import nonnegative_fit
from harness.collect.dsa_prefill_indexer_resource import STAGES, classify
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def counters(csv_path, markers):
    sequence = [line.split()[1:] for line in markers.read_text().splitlines() if line.startswith("counter ")]
    stages = []
    keys = ("dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum",
            "sm__ops_path_tensor_src_fp4_fp6_fp8_dst_fp32.sum")
    with csv_path.open() as f:
        for row in csv.DictReader(line for line in f if line.startswith('"')):
            if not row["ID"]:
                continue
            read, write, read_sectors, write_sectors, issued = (int(row[k].replace(",", "")) for k in keys)
            stages.append(dict(kernel=row["Kernel Name"], grid=[int(v) for v in re.findall(r"\d+", row["Grid Size"])],
                               l2_read=32 * read_sectors, l2_write=32 * write_sectors, dram_read=read,
                               dram_write=write, tensor_flops=issued))
    groups = list(zip(stages[::3], stages[1::3], stages[2::3], strict=True))
    chosen = sequence[:len(groups)]
    if not groups or sequence != chosen * (len(sequence) // len(groups)) or len({x[-1] for x in chosen}) != 1:
        raise ValueError("invalid application-replay markers")
    cases = []
    for (b, n, uuid), kernels in zip(chosen, groups, strict=True):
        if tuple(classify(s["kernel"]) for s in kernels) != STAGES:
            raise ValueError("profiler did not preserve gather, scan, Top-K order")
        cases.append(dict(shape=[int(b), int(n)], uuid=uuid, stages=dict(zip(STAGES, kernels, strict=True))))
    evidence = dict(rows=cases, csv_sha256=sha(csv_path), markers_sha256=sha(markers))
    return dict(evidence, id=digest(evidence))


def check_grids(stages, q, sm, field):
    expected = {"gather": [q.gather_ctas, 1, 1], "scan": [sm, 1, 1], "topk": [q.tokens, 1, 1]}
    for stage, grid in expected.items():
        observed = stages[stage] if field == "grid" else stages[stage][field]
        if observed["grid"] != grid or classify(stages[stage]["kernel"]) != stage:
            raise ValueError(f"native launch {stage} grid {observed['grid']} differs from {grid}")


def counter_ratios(evidence, sm, shapes):
    gather, scan_r, scan_w, scan_h, select, output = [], [], [], [], [], []
    for row in evidence["rows"]:
        b, n = row["shape"]
        q = model.chunk_work(b, n, sm)
        g, s, t = (row["stages"][key] for key in STAGES)
        check_grids(row["stages"], q, sm, "grid")
        if (s["tensor_flops"] != q.issued_flops or g["tensor_flops"] or t["tensor_flops"] or (b, n) not in shapes):
            raise ValueError(f"unexpected Tensor work at {(b, n)}")
        if q.tokens >= 300:
            gather.append((g["l2_read"] + g["l2_write"]) / (2 * model.KEY_BYTES * q.tokens))
        scan_r.append(s["l2_read"] / (q.tma_k_bytes + q.tiles * 128 * (128 + 4)))
        scan_w.append(s["l2_write"] / (q.splits * 2 * model.SPLIT * 4))
        if q.tokens >= 6000:
            scan_h.append((s["dram_read"] + s["dram_write"]) / (s["l2_read"] + s["l2_write"]))
        if q.select_scores >= 1000000:
            select.append(t["l2_read"] / (4 * q.select_scores))
        output.append(t["l2_write"] / (q.tokens * model.TOPK * 4))
    return dict(gather_sector_factor=median(gather), scan_read_factor=median(scan_r), logit_sector_factor=median(scan_w),
                scan_hbm_fraction=median(scan_h), select_read_factor=median(select), id_sector_factor=median(output))


def parallel_fit(actual, feature_axes, l2, hbm, limits, exposed):
    weight = actual ** -2
    best = None
    for weights in product(*limits, exposed):
        scalar = sum(a * rate for a, rate in zip(feature_axes, weights[:-1], strict=True))
        body = np.maximum.reduce((scalar, l2 * weights[-1], hbm))
        start = np.average(actual - body, weights=weight)
        if start <= 0:
            continue
        loss = np.average((actual - body - start) ** 2, weights=weight)
        if best is None or loss < best[0]:
            best = (loss, start, *weights)
    if best is None:
        raise ValueError("resource fit has no positive launch service")
    return list(map(float, best[1:]))


def build(probe, evidence, pilot, hw):
    sm = hw["inventory"]["sm_count"]
    if (probe["vllm"], pilot["vllm"], pilot["graph_mode"]) != ("0.32.0", "0.32.0", model.GRAPH_MODE):
        raise ValueError("unknown native software stack")
    for r in pilot["rows"]:
        b, n = r["shape"]
        c = model.shape(dict(family="dsa", boundary="indexer", requests=[dict(id=str(i), query_tokens=n, past_tokens=0) for i in range(b)]))
        if (c.main, list(c.chunks)) != (r["native"]["main"], r["native"]["chunks"]):
            raise ValueError(f"native worker pilot disagrees at {(b, n)}")
    chambers = {tuple(row["shape"]) for row in probe["rows"]}
    profile = dict(kind="b200_dsa_prefill_indexer", base_id=hw["id"], traffic=counter_ratios(evidence, sm, chambers))
    gather, scan, topk = [], [], []
    for row in probe["rows"]:
        b, n = row["shape"]
        q = model.chunk_work(b, n, sm)
        if row["logits_shape"] != [q.tokens, q.tokens] or row["logits_stride"] != q.logits_stride:
            raise ValueError(f"native FP32 logits shape/stride differs at {(b, n)}")
        check_grids(row["stages"], q, sm, "launch")
        _, resource = model.terms(q, hw, profile)
        times = {key: median(row["stages"][key]["samples_us"]) for key in STAGES}
        gather.append((1., b - 1, resource["gather_l2"], times["gather"]))
        scan.append((q.max_splits_per_cta - 1, q.max_tiles_per_cta - 1, resource["scan_l2"], resource["scan_hbm"], times["scan"]))
        topk.append(((q.tokens - 1) / sm, q.select_scores / 1e6, resource["topk_l2"], resource["topk_hbm"], times["topk"]))

    g = np.array(gather)
    profile["gather"] = dict(zip(("launch_us", "per_request_us", "l2_scale"), nonnegative_fit(g[:, :-1], g[:, -1]), strict=True))
    splits, tiles, l2, hbm, actual = np.array(scan).T
    s = parallel_fit(actual, (splits, tiles), l2, hbm, (np.arange(.24, .751, .02), np.arange(0., .751, .025)), np.arange(.4, 1.61, .05))
    profile["scan"] = dict(zip(("launch_us", "split_us", "tile_us", "l2_exposure"), s, strict=True))
    waves, scores, l2, hbm, actual = np.array(topk).T
    t = parallel_fit(actual, (waves, scores), l2, hbm, (np.arange(.2, .601, .01), np.arange(1., 5.01, .1)), np.arange(.4, 2.21, .1))
    profile["topk"] = dict(zip(("launch_us", "row_wave_us", "per_million_scores_us", "l2_exposure"), t, strict=True))
    profile["provenance"] = dict(probe=probe["id"], counters=evidence["id"], default_worker_pilot=pilot["id"])
    return dict(profile, id=digest(profile))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    c = sub.add_parser("counters")
    for field in ("csv", "markers", "out"):
        c.add_argument(field, type=Path)
    b = sub.add_parser("build")
    for field in ("probe", "evidence", "pilot", "out"):
        b.add_argument(field, type=Path)
    a = p.parse_args()
    profile = (counters(a.csv, a.markers) if a.action == "counters"
               else build(verified(a.probe), verified(a.evidence), verified(a.pilot), load_resource()))
    persist(a.out, profile)
