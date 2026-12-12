"""Calibrate the CSA mapper, checking FlashMLA reuse and locality evidence."""

import argparse
import csv
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4 import csa as model, decode as core
from attention_sim.hardware.resource import load_resource
from harness.calibration.v4_decode_resource import METRICS
from harness.native import persist, sha
from harness.validation.mla_eval import verified
from harness.validation.worker_paged_decode import compare


def check_launch(stages, b):
    mapper = stages["map_indices"]
    main = stages["main"]
    a, m = mapper["launch"], main["launch"]
    if (mapper["kernel"] != "Kernel" or a["grid"] != [b, 1, 1] or a["block"] != [128, 1, 1]
            or a["shared memory"] != 16 or a["registers per thread"] != 31
            or "head64::flash_fwd_splitkv" not in main["kernel"]
            or m["grid"] != [1, b, 1] or m["block"] != [384, 1, 1]):
        raise ValueError("native CSA mapper or direct FlashMLA launch differs")


def check_worker(worker):
    layers = worker["layout"]
    window, comp = (layers[name] for name in ("model.layers.1.attn.swa_cache", "model.layers.1.attn"))
    for page, tokens, ratio in ((window, 64, 1), (comp, 256, 4)):
        if (page["dtype"], page["shape"][1:], page["logical_page_tokens"], page["tokens_per_state"],
                page["bytes_per_page"], page["strides"][1:]) != ("torch.uint8", [64, 584], tokens, ratio, 37440, [584, 1]):
            raise ValueError("unexpected packed CSA KV layout")
        if page["strides"][0] < page["bytes_per_page"] or page["strides"][0] % 576:
            raise ValueError("invalid packed-page alignment")
    if comp["backend"] != core.BACKEND:
        raise ValueError("worker did not select V4 FlashMLA")
    for sample in worker["samples"]:
        b, p = sample["batch"], sample["past"]
        if sample["schedule"] != [0, 0, b, b] or sample["graph_launches"] != 1 or len(sample["selection"]) != b:
            raise ValueError("unexpected worker decode step")
        check_launch(sample["launches"], b)
        committed = (p + 1) // model.RATIO
        valid = min(committed, model.TOPK)
        for ids in sample["selection"]:
            if (len(ids) != model.TOPK or len(set(ids[:valid])) != valid
                    or any(i < 0 or i >= committed for i in ids[:valid]) or any(i != -1 for i in ids[valid:])):
                raise ValueError("worker CSA commit or selected-ID prefix differs")
    shape_pairs = {(r["batch"], r["past"]) for r in worker["samples"]}
    if not {(1, 2), (1, 3), (1, 2046), (1, 2047)} <= shape_pairs:
        raise ValueError("worker pilot is missing CSA boundaries")
    return dict(window_page_stride=window["strides"][0], compressed_page_stride=comp["strides"][0],
                compressed_page_bytes=comp["bytes_per_page"], compressed_entries_per_page=comp["shape"][1])


def counters(source, log):
    lines = (line for line in source.read_text().splitlines() if line.startswith('"'))
    samples = []
    for r in csv.DictReader(lines):
        if not r["ID"]:
            continue
        kernel = r["Kernel Name"]
        if "flash_fwd_splitkv_mla_fp8_sparse_kernel" not in kernel:
            raise ValueError(f"unexpected counter kernel {kernel}")
        grid = [int(r[f"launch__grid_dim_{axis}"]) for axis in "xyz"]
        values = {k: int(r[v].replace(",", "")) for k, v in METRICS.items()}
        samples.append(dict(grid=grid, **values))
    markers = list(dict.fromkeys(tuple(line.split()[1:]) for line in log.read_text().splitlines()
                                 if line.startswith("counter ")))
    if len(samples) != len(markers) or not markers:
        raise ValueError("counter capture does not match CSA probe markers")
    rows = []
    for (batch, past, cache, cluster, _), main in zip(markers, samples, strict=True):
        b, p = int(batch), int(past)
        if main["grid"] != [1, b, 1]:
            raise ValueError("counter grid differs from the CSA launch schedule")
        rows.append(dict(batch=b, past=p, cache=cache, clustered=bool(int(cluster)), main=main))
    body = dict(source_sha256=sha(source), uuid=markers[0][-1], l2_sector_bytes=32, rows=rows)
    return dict(body, id=digest(body))


def check_counters(evidence, hw):
    seen = {}
    for row in evidence["rows"]:
        b, p = row["batch"], row["past"]
        ids = tuple(model.private_selection(p, i, clustered=row["clustered"]) for i in range(b))
        case = model.Case(core.Decode("swa", (p,) * b), ids, "explicit")
        work, _, _ = model.work_geometry(case, hw["inventory"]["sm_count"])
        main = row["main"]
        if main["bf16_flops"] != core.traffic(work)["issued_bf16_flops"] or main["fp8_path_flops"]:
            raise ValueError("counter precision or issued tile count differs from native CSA")
        seen.setdefault((b, p, row["clustered"]), {})[row["cache"]] = main["hbm_read_bytes"]
    if not any(s["cold"] > s["hot"] for s in seen.values() if "cold" in s):
        raise ValueError("CSA counter evidence is missing a cold-cache response")


def build(probes, worker, counter_data):
    calibration, native, evidence = map(verified, (probes, worker, counter_data))
    hardware = load_resource()
    shared = core.load_decode_profile(hardware)
    layout = check_worker(native)
    check_counters(evidence, hardware)
    samples = []
    for row in calibration["rows"]:
        check_launch(row["hot"], len(row["past"]))
        samples.append(row["hot"]["map_indices"]["us"])
    locality, positive = [], []
    for row in calibration["locality"]:
        b, p = len(row["past"]), row["past"][0]
        stage_samples = []
        for state in ("clustered", "scattered"):
            for trial in row[state]:
                check_launch(trial, b)
            stage_samples.append([v for trial in row[state] for v in trial["main"]["samples_us"]])
        comparison = compare(*stage_samples, {"measured": 0.}, {"measured": 0.})
        delta = comparison["actual_delta_us"]
        locality.append(dict(batch=b, past=p, delta_us=delta, noise_us=comparison["noise_us"],
                             decisive=comparison["decisive"]))
        if comparison["decisive"] and delta > 0:
            pages = max(len({v // model.PAGE_ENTRIES for v in model.private_selection(p, i)}) for i in range(b))
            positive.append(delta / (pages - model.TOPK // model.PAGE_ENTRIES))
    body = dict(kind="b200_v4_csa_resource", base_id=hardware["id"], shared_core_id=shared["id"], map_us=median(samples),
                layout=layout, calibration_locality=locality, provenance=dict(
                    probe_id=calibration["id"], worker_id=native["id"], counter_id=evidence["id"]))
    decisive = sum(row["decisive"] for row in locality)
    if len(positive) >= 3 and len(positive) / decisive >= .85:
        body["locality_us_per_page"] = median(positive)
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
