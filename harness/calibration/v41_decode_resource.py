"""Build a frozen B200 profile from staged and paired native MegaAttention probes."""

import argparse
import csv
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import decode as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.dsa_indexer_resource import nonnegative_fit
from harness.native import persist, sha
from harness.validation.mla_eval import verified
from microbench.v41_decode_resource import check_core, check_map, cluster, layouts, span, spec

METRICS = {
    "hbm_read_bytes": "dram__bytes_read.sum",
    "hbm_write_bytes": "dram__bytes_write.sum",
    "l2_read_sectors": "lts__t_sectors_op_read.sum",
    "bf16_flops": "sm__ops_path_tensor_src_bf16_dst_fp32.sum",
    "fp8_path_flops": "sm__ops_path_tensor_src_fp4_fp6_fp8_dst_fp32.sum",
}


def counter_evidence(source, log):
    rows = []
    parsed = csv.DictReader(line for line in source.read_text().splitlines() if line.startswith('"'))
    kernels = (e for e in parsed if e["ID"])
    markers = (line.split()[1:] for line in log.read_text().splitlines() if line.startswith("counter "))
    for e, (ratio, batch, past, regime, flops, unique) in zip(kernels, markers, strict=True):
        values = {k: int(e[v].replace(",", "")) for k, v in METRICS.items()}
        if ("fwd_kernel<Kernel<Config" not in e["Kernel Name"] or int(e["launch__grid_dim_x"]) != int(batch)
                or values["fp8_path_flops"] or abs(values["bf16_flops"]/int(flops)-1) >= .01):
            raise ValueError("counter does not match the BF16-issued MegaAttention schedule")
        rows.append(dict(ratio=int(ratio), batch=int(batch), past=int(past), cache=regime,
                         issued_bf16_flops=int(flops), unique_kv_sector_bytes=int(unique), **values))
    if len(rows) != 18:
        raise ValueError("counter capture incomplete")
    body = dict(protocol="native_mega_ncu_kernel_counters", source_sha256=sha(source), rows=rows)
    return dict(body, id=digest(body))


def probes(probe, worker, mode):
    if probe["worker_id"] != worker["id"] or probe["protocol"] != "v41_mega_stage_probe":
        raise ValueError("microbenchmarks use a different worker layout")
    grouped = {}
    for r in probe["rows"]:
        ratio, batch, pos, indices = (r[k] for k in ("ratio", "batch", "past", "indices"))
        case = model.shape(spec(ratio, [pos]*batch, r["cache"]), worker["graph_batches"])
        if indices == "clustered":
            case = cluster(case)
        work = model.geometry(case, mode[str(ratio)])
        if digest({k: work[k] for k in r["work"]}) != digest(r["work"]):
            raise ValueError("probe geometry changed")
        taps = r["stages"]
        check_core(ratio, batch, taps["fused"])
        if ratio:
            check_map(batch, taps["map"])
        grouped.setdefault((ratio, batch, pos, indices), {})[r["cache"]] = (work, taps)
    return grouped


def hot_locality(grouped):
    x, y = [], []
    for (ratio, b, pos, indices), hot in grouped.items():
        if ratio != 1 or indices != "clustered":
            continue
        c, ct = hot["hot"]
        v, vt = grouped[ratio, b, pos, "random"]["hot"]
        x.append(model.dense_placement(c, ratio) - model.dense_placement(v, ratio))
        a, z = ct["fused"], vt["fused"]
        delta = a["us"] - z["us"]
        noise = max(.03*min(a["us"], z["us"]),
                    3*max(median(abs(k-e["us"]) for k in e["samples_us"]) for e in (a, z)))
        y.append(delta if abs(delta) > noise else 0.)
    decisive = [d for d in y if d]
    if not decisive or sum(d > 0 for d in decisive)/len(decisive) < .75:
        return 0.
    return max(0., float(np.dot(x, y)/np.dot(x, x)))


def build(probe, worker, counters):
    hw = load_resource()
    mode = layouts(worker)
    grouped = probes(probe, worker, mode)
    local = hot_locality(grouped)
    xhot, yhot = ({k: [] for k in ("swa", "compressed")} for _ in range(2))
    xcold, ycold = [], []
    mapping = {"hot": [], "cold": []}
    for (ratio, _, _, _), pair in grouped.items():
        w, ht = pair["hot"]
        _, ct = pair["cold"]
        name = "compressed" if ratio else "swa"
        depth = w["longest_tiles"]-1
        placement = local * model.dense_placement(w, ratio)
        xhot[name].append((1., depth))
        yhot[name].append(ht["fused"]["us"] - placement)
        xcold.append((float(not ratio), float(bool(ratio)), 1/w["graph_batch"],
                      model.memory_service(w, hw)["hbm_us"], w["max_compressed_tile_page_visits"]))
        ycold.append(ct["fused"]["us"] - ht["fused"]["us"] + placement)
        if ratio:
            for state, (_, taps) in pair.items():
                mapping[state].append(median(span(taps)) - taps["fused"]["us"])
    warm = {name: dict(zip(("setup_us", "kv_tile_us"),
                           nonnegative_fit(np.array(xhot[name]), np.array(yhot[name])), strict=True))
            for name in xhot}
    cold = dict(zip(("swa", "compressed", "low_cta_us", "hbm_exposure", "page_visit_us"),
                    nonnegative_fit(np.array(xcold), np.array(ycold)), strict=True))
    body = dict(kind="b200_v41_mega_decode", base_id=hw["id"], flashmla_revision=model.FLASHMLA_REVISION,
                worker_id=worker["id"], probe_id=probe["id"], counter_id=counters["id"],
                layouts=mode, graph_batches=worker["graph_batches"], warm=warm, cold=cold,
                map_us={k: median(v) for k, v in mapping.items()}, c1_dense_tile_us=local, verified_ratios=[])
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command", required=True)
    for command, fields in (("counters", ("source", "log", "out")),
                            ("build", ("probe", "worker", "counters", "out"))):
        sub = cmds.add_parser(command)
        for field in fields:
            sub.add_argument(field, type=Path)
    a = p.parse_args()
    result = counter_evidence(a.source, a.log) if a.command == "counters" else build(
        verified(a.probe), verified(a.worker), verified(a.counters))
    persist(a.out, result)
