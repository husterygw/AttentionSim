"""Fit two exposed gather costs from paired detached probes, with counter checks."""

import argparse
import csv
from math import ceil
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa.geometry import CAPACITY, HEADS, QK, TILE, VALUE
from attention_sim.paths.dsa.execute import load_sparse_profile
from attention_sim.paths.dsa.gather_layout import locality, reorder
from attention_sim.hardware.resource import load_resource, stream_rate
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def counters(path, log):
    starts = [line.split()[1:] for line in log.read_text().splitlines() if line.startswith("counter ")]
    with path.open() as src:
        rows = [row for row in csv.DictReader(line for line in src if line.startswith('"')) if row["ID"]]
    ids = {stamp[-1] for stamp in starts}
    if len(ids) != 1:
        raise ValueError("expected counter data from a single B200")
    metrics = []
    for stamp, row in zip(starts, rows, strict=True):
        n, k, shared = map(int, stamp[:3])
        mode, order = stamp[3:5]
        grid = int(row["Grid Size"].split(",")[0].strip(" ("))
        flops = int(row["sm__ops_path_tensor_src_bf16_dst_fp32.sum"])
        expected = n * ceil(k/TILE) * TILE * 2 * HEADS * (QK+VALUE) if mode == "overlap" else 0
        if "sparse_attn_fwd_kernel" not in row["Kernel Name"] or grid != 2*n or flops != expected:
            raise ValueError("detached probe kernel, cluster geometry or FLOP mismatch")
        metrics.append(dict(rows=n, length=k, shared=bool(shared), mode=mode, order=order,
                            tensor_flops=flops, grid_ctas=grid,
                            l2_read_bytes=32*int(row["lts__t_sectors_op_read.sum"]),
                            dram_read_bytes=int(row["dram__bytes_read.sum"])))
    doc = dict(rows=metrics, uuid=ids.pop(), csv_sha256=sha(path), log_sha256=sha(log))
    return dict(doc, id=digest(doc))


def scatter(n, k, shared, order, seed):
    offset = np.arange(n)[:, None] * (1 if shared else CAPACITY)
    ids = (np.arange(k)[None, :] + offset) % (CAPACITY if shared else CAPACITY*n)
    ids.sort(axis=1)
    ids = reorder(ids, order, np.random.default_rng(seed))
    return sum(max(locality(row[i:i+TILE])) * min(TILE, k-i)
               for row in ids for i in range(0, k, TILE)) / (n*k)


def paired_delta(timing, n, k, shared, mode, order):
    a, b = (timing[n, k, shared, mode, name] for name in ("ordered", order))
    return median(y-x for x, y in zip(a, b, strict=True))


def fit(probes, counter_data, hardware, baseline):
    metadata = ("rows", "length", "shared", "mode", "order")
    observed = {tuple(r[k] for k in metadata): r for r in counter_data["rows"]}
    timing = {tuple(r[k] for k in metadata): r["samples_us"] for r in probes["rows"]}
    justifications = []
    # Two resident-grid sizes where the detached overlap counter suite contains
    # both a near-L2-only contrast and a private case with substantial DRAM.
    for n in (74, 148):
        def row(shared, order):
            return observed[n, 1920, shared, "overlap", order]

        hot = row(True, "ordered")
        grouped = row(True, "grouped")
        private = row(False, "ordered")
        if not (grouped["l2_read_bytes"] > hot["l2_read_bytes"] and
                max(hot["dram_read_bytes"], grouped["dram_read_bytes"]) * 10 < private["dram_read_bytes"]):
            raise ValueError("counter controls did not separate L2-dominant and HBM-active cases")
        justifications.append(dict(rows=n, length=1920, l2_group_delta_bytes=grouped["l2_read_bytes"]-hot["l2_read_bytes"],
                                   shared_group_dram_bytes=grouped["dram_read_bytes"],
                                   private_dram_bytes=private["dram_read_bytes"]))
    sm = hardware["inventory"]["sm_count"]
    l2_rate = stream_rate(hardware, "l2", 32768, sm)
    hbm_rate = stream_rate(hardware, "hbm", 32768, sm)
    retained = baseline["services"]["retained_kv_bytes"]
    # Fit exposed service from detached overlap timing. Gather-only probes and
    # counters establish which tier is active. Native kernels are held out.
    domains = [(n, k, o) for n in (74, 148) for k in (1536, 1920, 2048)
               for o in ("grouped", "shuffled")]
    l2 = []
    for n, k, order in domains:
        feature = scatter(n, k, True, order, probes["seed"])
        service = n*k*2*(QK+VALUE)/l2_rate
        l2.append(paired_delta(timing, n, k, True, "overlap", order) / (feature*service))
    l2_coefficient = median(l2)
    hbm = []
    for n, k, order in domains:
        feature = scatter(n, k, False, order, probes["seed"])
        misses = n*k*2*QK - retained
        hit_l2 = retained / (2*QK) * 2*(QK+VALUE) / l2_rate
        delta = paired_delta(timing, n, k, False, "overlap", order)
        hbm.append((delta - feature*hit_l2*l2_coefficient) / (feature*misses/hbm_rate))
    hbm_coefficient = median(hbm)
    if min(l2_coefficient, hbm_coefficient) <= 0:
        raise ValueError("independent probes did not identify two positive exposed costs")
    result = {k: v for k, v in baseline.items() if k != "id"}
    result.update(layout_model="gather4_groups",
                  services=dict(baseline["services"], layout_extra=l2_coefficient, hbm_scatter_extra=hbm_coefficient),
                  provenance=dict(baseline["provenance"], baseline_layout=baseline["id"], gather4_timing=probes["id"],
                                  gather4_counters=counter_data["id"], gather4_tier_controls=justifications))
    return dict(result, id=digest(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("probe", "csv", "log", "counters", "profile"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    data = counters(args.csv, args.log)
    persist(args.counters, data)
    hw = load_resource()
    persist(args.profile, fit(verified(args.probe), data, hw, load_sparse_profile(hw)))
