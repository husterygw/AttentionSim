"""Freeze independent V4.1 writer services and graph hand-off estimates."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import compressor as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.dsa_indexer_resource import nonnegative_fit
from harness.native import persist
from harness.validation.mla_eval import verified
from microbench.v41_compressor import worker_layouts


def gemm_comparison(native):
    from attention_sim.paths.deepseek_v4.worker_module import gemm_profile
    from gemm_sim.registry import library_prediction

    p = gemm_profile("bf16")
    rows = []
    for m in (1, 4, 8, 16, 24, 32):
        result = library_prediction(dict(dtype="bf16", m=m, n=128, k=512), p)["prediction"]
        rows.append(dict(m=m, native_kernel=model.wk_route(m), native_us=median(native[m]),
                         gemm_sim_us=result["us"]))
    # The generic BF16 profile's six-weight replay does not select the two
    # observed resident wk kernels. The timing comes from the matched probes.
    return dict(profile_id=p["id"], timing_source="native_resident_wk", comparison=rows)


def build(worker, probes):
    if (probes["worker_id"], probes["protocol"], probes["device"]) != (
            worker["id"], "v41_compressor_stage_probes", "NVIDIA B200"):
        raise ValueError("writer probe provenance differs from the worker audit")
    hw = load_resource()
    layout = worker_layouts(worker)
    data = {s: ([], []) for s in model.STAGES}
    native, rows = {}, []
    for row in probes["rows"]:
        case = model.shape(row["spec"], worker["graph_batches"])
        g = model.geometry(case)
        work = model.features(case, g, hw)
        measured = row["isolated"]["stages"]
        native.setdefault(g["graph_batch"], []).append(measured["wk"]["us"])
        for key, (x, y) in data.items():
            x.append(work[key])
            y.append(measured[key]["us"])
        rows.append((work, median(row["graph_us"]), median(row["serial_graph_us"])))
    coeff = {key: nonnegative_fit(np.array(x), np.array(y)) for key, (x, y) in data.items()}
    gap, serial_gap = [], []
    for work, t, ts in rows:
        d = {key: sum(a*b for a, b in zip(coeff[key], work[key], strict=True)) for key in coeff}
        gap.append(t-d["save"]-max(d["main_store"], d["wk"]+d["index_store"]))
        serial_gap.append(ts-sum(d.values()))
    body = dict(kind="b200_v41_compressor", base_id=hw["id"], worker_id=worker["id"], probe_id=probes["id"],
                graph_batches=worker["graph_batches"], layouts=layout, stages=coeff,
                graph_gap_us=max(0., median(gap)), serial_graph_gap_us=max(0., median(serial_gap)),
                wk_gemm=gemm_comparison(native), verified_routes=[])
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("worker", "probes", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    persist(a.out, build(verified(a.worker), verified(a.probes)))
