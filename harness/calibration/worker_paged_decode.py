"""Freeze worker decode dispatch and detached cache/launch evidence."""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median

from attention_sim.hardware.loader import digest, page_profile
from attention_sim.paths.sm100 import runtime_profile
from attention_sim.hardware.resource import load_resource, stream_rate
from attention_sim.paths.dense.paged import KV_HEADS, PAGE_BYTES, RECIPE_PREFIX
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def mode(kernel):
    if kernel.startswith(RECIPE_PREFIX):
        if "MultiCtasKvCga" in kernel:
            return "cluster"
        if "MultiCtasKv" in kernel:
            return "global_split"
        if "Persistent" in kernel:
            return "persistent"
    raise ValueError(f"unsupported observed worker kernel {kernel}")


def counters(csv_path, log):
    labels = [line.split()[1:] for line in log.read_text().splitlines() if line.startswith("counter ")]
    with csv_path.open() as src:
        rows = [r for r in csv.DictReader(line for line in src if line.startswith('"')) if r["ID"]]
    result = []
    for meta, r in zip(labels, rows, strict=True):
        batch, length, state, uuid = meta
        n, k = int(batch), int(length)
        kernel = r["Kernel Name"]
        grid = [int(x) for x in re.findall(r"\d+", r["Grid Size"])]
        dispatch = mode(kernel)
        tensor = int(r["sm__ops_path_tensor_src_bf16_dst_fp32.sum"])
        if tensor != 4*n*8*8*((k+255)//256)*256*128:
            raise ValueError("Tensor count differs from the observed Q8/KV256 recipe")
        result.append(dict(batch=n, length=k, state=state, uuid=uuid, grid=grid, mode=dispatch,
                           tensor_flops=tensor, cluster_size=int(r["launch__cluster_size"]),
                           l2_read_bytes=32*int(r["lts__t_sectors_op_read.sum"]),
                           dram_read_bytes=int(r["dram__bytes_read.sum"])))
    if not result or len({r["uuid"] for r in result}) != 1:
        raise ValueError("expected matched counters from one B200")
    doc = dict(rows=result, source_sha256=sha(csv_path), log_sha256=sha(log))
    return dict(doc, id=digest(doc))


def build(survey, diagnostics, counters_data, hardware):
    batch = {}
    shells = {}
    proof = {(r["batch"], r["mode"]): r["cluster_size"] for r in counters_data["rows"]}
    for row in survey:
        if len(row["stages"]) != 1:
            raise ValueError("an unexpected visible reduction changed the execution boundary")
        stage, = row["stages"]
        n, k = row["b"], row["k"]
        geometry = stage["launch"]
        dispatch = mode(stage["kernel"])
        cluster = proof.get((n, dispatch), geometry["grid"][0] if dispatch=="cluster" else 1)
        card = dict(mode=dispatch, kernel=stage["kernel"], grid=geometry["grid"], block=geometry["block"],
                    cluster_size=cluster, shared_memory=geometry["shared memory"], registers=geometry["registers per thread"])
        if batch.setdefault(str(n), card) != card:
            raise ValueError(f"dispatch changes with actual KV length for batch {n}")
        if k <= 16:
            # One page is already covered by the subsequent steady memory service.
            minimal = n*PAGE_BYTES/stream_rate(hardware, "hbm", 16384, n*KV_HEADS)
            shells.setdefault(dispatch, []).append(max(0., stage["us"]-minimal))
    grouped = {(r["batch"], r["length"], r["state"]): r for r in counters_data["rows"]}
    samples = []
    occupancy = []
    capacity = hardware["inventory"]["l2_bytes"]
    for n, k in {(r["batch"], r["length"]) for r in counters_data["rows"]}:
        warm, cold, wrote = (grouped[n,k,s] for s in ("warm", "cold", "after_kv_write"))
        if not (warm["grid"] == cold["grid"] == wrote["grid"]):
            raise ValueError("different cache state changed launch geometry")
        if warm["grid"] != batch[str(n)]["grid"] or warm["mode"] != batch[str(n)]["mode"]:
            raise ValueError("counter dispatch differs from calibrated worker route")
        retained = cold["dram_read_bytes"]-warm["dram_read_bytes"]
        if k >= 512 and retained >= 1_000_000:
            samples.append((cold["l2_read_bytes"]-warm["l2_read_bytes"])/retained)
        if 0.1*cold["dram_read_bytes"] < warm["dram_read_bytes"] < .9*cold["dram_read_bytes"] < .9*capacity:
            occupancy.append(retained)
    if not samples or not occupancy:
        raise ValueError("missing warm/cold counter contrast")
    updates = {}
    for row in diagnostics["rows"]:
        if len(row["update"]) != 1 or "reshape_and_cache_flash_kernel" not in row["update"][0]["kernel"]:
            raise ValueError("unexpected detached BF16 KV writer")
        updates.setdefault(str(row["batch"]), []).append(row["update"][0]["us"])
    doc = dict(kind="b200_worker_paged_bf16_gqa", base_id=hardware["id"], waves_id=runtime_profile()["id"],
               dispatch=batch, shell_us={k:median(v) for k,v in shells.items()},
               update_us={k:median(v) for k,v in updates.items()},
               cache=dict(resident_kv_bytes=int(median(occupancy)), l2_miss_requests_per_byte=max(0.,median(samples))),
               provenance=dict(paired_core=diagnostics["id"], traffic=counters_data["id"],
                               page_probe=page_profile()["id"],
                               layout="HND, page 16, Q32/KV8 BF16", vllm="0.32.0"))
    return dict(doc, id=digest(doc))


def extend_readiness(profile, probe):
    if probe["eviction"] != "read" or probe["sampling"] != "balanced_same_graph":
        raise ValueError("first-readiness calibration requires paired read-only controls")
    # Same launch, pages, and values. A short replay limits the measured
    # differential to cache readiness instead of long-stream bandwidth.
    samples = []
    for row in probe["rows"]:
        if row["length"]>1536:
            continue
        times = row["times_us"]
        samples.append(median(c-a for c,a in zip(times["cold"],times["after_kv_write"],strict=True)))
    credit = median(samples)
    if not 0. < credit < 2.:
        raise ValueError("the paired probe did not isolate a positive sub-2-us readiness effect")
    updated = {k:v for k,v in profile.items() if k != "id"}
    updated["cache"] = dict(profile["cache"], append_ready_credit_us=credit)
    updated["cluster_tail_probe"] = page_profile()["id"]
    updated["provenance"] = dict(profile["provenance"], base_candidate=profile["id"], paired_readiness=probe["id"])
    return dict(updated,id=digest(updated))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    for action, fields in {
        "counters": ("csv", "log", "out"),
        "build": ("survey", "diagnostic", "evidence", "out"),
        "extend": ("profile", "probe", "out"),
    }.items():
        command = sub.add_parser(action)
        for field in fields:
            command.add_argument(field, type=Path)
    a = parser.parse_args()
    if a.action == "counters":
        result = counters(a.csv, a.log)
    elif a.action == "build":
        result = build(json.loads(a.survey.read_text()), verified(a.diagnostic), verified(a.evidence), load_resource())
        result["provenance"]["survey_sha256"] = sha(a.survey)
        result["id"] = digest({k: v for k, v in result.items() if k != "id"})
    else:
        result = extend_readiness(verified(a.profile), verified(a.probe))
    persist(a.out, result)
