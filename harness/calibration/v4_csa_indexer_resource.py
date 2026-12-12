"""Freeze CSA-only selector and setup costs from B200 stage probes."""

import argparse
import csv
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa import decode_indexer as dsa_indexer
from attention_sim.paths.deepseek_v4 import csa_indexer as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.v4_decode_resource import METRICS
from harness.native import persist, sha
from harness.validation.mla_eval import verified
from harness.validation.v4_decode import fit


def selector_name(name):
    for label in ("cooperative", "filtered", "sampled"):
        if label in name.lower():
            return label
    raise ValueError(f"unexpected native CSA selector {name}")


def check_launch(past, stages):
    b = len(past)
    g = model.geometry(past, 148)
    if ("vectorized_elementwise_kernel" not in stages["clear"]["kernel"]
            or "sm100_paged_mqa_logits" not in stages["scan"]["kernel"]
            or selector_name(stages["topk"]["kernel"]) != g["topk_kernel"]
            or stages["clear"]["launch"]["grid"] != [(b + 1) // 2, 1, 1]
            or stages["scan"]["launch"]["grid"] != g["scan_grid"]
            or stages["topk"]["launch"]["grid"] != g["selector_grid"]):
        raise ValueError(f"native CSA stage or grid differs at B={b}, max past={max(past)}")


def check_worker(worker):
    layout = worker["layout"]
    if (layout["dtype"], layout["shape"][1:], layout["strides"][1:], layout["page_bytes"],
            layout["logical_page_tokens"], layout["tokens_per_state"]) != ("torch.uint8", [64, 132], [132, 1], 8640, 256, 4):
        raise ValueError("unexpected CSA index-cache layout")
    rows = worker["rows"]
    for r in rows:
        b, p = r["batch"], r["past"]
        if r["schedule"] != [0, 0, b, b] or r["graphs"] < 1 or r["lengths"] != [min((p + 1) // 4, 512)] * b:
            raise ValueError("CSA worker decode step or selected counts differ")
        metadata, scan, select = r["kernels"]
        grid = select["launch"]["grid"]
        leaf, predicted, _ = model.dispatch(grid[0], [p + 1])
        if ("metadata" not in metadata["kernel"] or scan["launch"]["grid"] != [148, 1, 1]
                or grid[0] < b or grid != predicted or selector_name(select["kernel"]) != leaf):
            raise ValueError("CSA worker selector differs from its graph rows")
    if not {(1, 2), (1, 3), (1, 2046), (1, 2047), (63, 51), (64, 51), (65, 51)} <= {
            (r["batch"], r["past"]) for r in rows}:
        raise ValueError("CSA worker dispatch probes are incomplete")


def counters(source, log):
    lines = (line for line in source.read_text().splitlines() if line.startswith('"'))
    samples = []
    for r in csv.DictReader(lines):
        if not r["ID"]:
            continue
        kernel = r["Kernel Name"].split("<", 1)[0]
        grid = [int(r[f"launch__grid_dim_{axis}"]) for axis in "xyz"]
        metrics = {k: int(r[v].replace(",", "")) for k, v in METRICS.items()}
        samples.append(dict(kernel=kernel, grid=grid, **metrics))
    markers = list(dict.fromkeys(tuple(line.split()[1:]) for line in log.read_text().splitlines()
                                 if line.startswith("counter ")))
    if not markers or len(samples) != 2 * len(markers):
        raise ValueError("CSA indexer profiler launches do not match the named cases")
    rows, memory = [], {}
    for (b, p, cache, _), scan, topk in zip(markers, samples[::2], samples[1::2], strict=True):
        b, p = int(b), int(p)
        g = model.geometry([p] * b, 148)
        if ("sm100_paged_mqa_logits" not in scan["kernel"] or scan["grid"] != g["scan_grid"]
                or scan["fp8_path_flops"] != g["issued_tensor_flops"] or scan["bf16_flops"] or topk["bf16_flops"]
                or topk["fp8_path_flops"] or topk["grid"] != g["selector_grid"]
                or selector_name(topk["kernel"]) != g["topk_kernel"]):
            raise ValueError(f"CSA counters differ from native work or geometry for {(b, p)}")
        rows.append(dict(batch=b, past=p, cache=cache, scan=scan, topk=topk))
        memory.setdefault((b, p), {})[cache] = scan["hbm_read_bytes"]
    if sum(s["cold"] > s["hot"] for s in memory.values() if "cold" in s) < 4:
        raise ValueError("insufficient cold index-cache counter evidence")
    body = dict(rows=rows, source_sha256=sha(source), uuid=markers[0][-1], l2_sector_bytes=32)
    return dict(body, id=digest(body))


def build(probes, worker, counter_data):
    native, pilot, evidence = map(verified, (probes, worker, counter_data))
    check_worker(pilot)
    if native["index_stride"] != pilot["layout"]["strides"][0]:
        raise ValueError("prepared probes differ from the worker KV stride")
    hw = load_resource()
    shared = dsa_indexer.load_indexer_profile(hw)
    fit_x, fit_y = {k: [] for k in ("cooperative", "persistent")}, {k: [] for k in ("cooperative", "persistent")}
    clear, empty = [], []
    for r in native["rows"]:
        past, stages = r["past"], r["hot"]
        check_launch(past, stages)
        g = model.geometry(past, hw["inventory"]["sm_count"])
        group = model.selector_group(g["topk_kernel"])
        fit_x[group].append(model.selector_terms(g))
        fit_y[group].append(stages["topk"]["us"])
        clear.append(stages["clear"]["us"])
        if not g["splits"]:
            empty.append(stages["scan"]["us"])
    body = dict(kind="b200_v4_csa_indexer", base_id=hw["id"], shared_scan_id=shared["id"],
                buffer_clear_us=median(clear), empty_scan_us=median(empty),
                selector={k: fit(fit_x[k], fit_y[k]) for k in fit_x}, index_layout=pilot["layout"],
                provenance=dict(probe_id=native["id"], worker_id=pilot["id"], counter_id=evidence["id"]))
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, names in (("counters", ("csv", "log")), ("build", ("probes", "worker", "evidence"))):
        command = sub.add_parser(action)
        for name in (*names, "out"):
            command.add_argument(name, type=Path)
    a = p.parse_args()
    persist(a.out, counters(a.csv, a.log) if a.action == "counters" else build(a.probes, a.worker, a.evidence))
