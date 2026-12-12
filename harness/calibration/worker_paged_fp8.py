"""Build the E4M3 worker profile from detached B200 probes."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, page_profile
from attention_sim.paths.sm100 import runtime_profile
from attention_sim.paths.dense import paged_fp8 as fp8
from attention_sim.hardware.resource import load_resource, stream_rate
from attention_sim.paths.dense import paged as bf16
from harness.validation.worker_paged_decode import spec
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def mode(kernel):
    if kernel.startswith(fp8.RECIPE_PREFIX):
        if "MultiCtasKvCga" in kernel:
            return "cluster"
        if "MultiCtasKv" in kernel:
            return "global_split"
        if "Persistent" in kernel:
            return "persistent"
    raise ValueError(f"unmatched FP8 kernel {kernel}")


def counters(csv_path, log):
    labels = [line.split()[1:] for line in log.read_text().splitlines() if line.startswith("counter ")]
    with csv_path.open() as f:
        rows = [r for r in csv.DictReader(line for line in f if line.startswith('"')) if r["ID"]]
    if rows and len(labels) > len(rows):
        sequence = labels[:len(rows)]
        if len(labels) % len(rows) or labels != sequence * (len(labels) // len(rows)):
            raise ValueError("application replay changed the precision sweep order")
        labels = sequence
    evidence = []
    for (batch, length, state, uuid), row in zip(labels, rows, strict=True):
        b, k = int(batch), int(length)
        fp8_ops = int(row["sm__ops_path_tensor_src_fp4_fp6_fp8_dst_fp32.sum"])
        bf16_ops = int(row["sm__ops_path_tensor_src_bf16_dst_fp32.sum"])
        if fp8_ops != 4 * b * 8 * 8 * ((k + 255) // 256) * 256 * 128 or bf16_ops != 0:
            raise ValueError(f"unexpected Tensor operations at {b, k}: {fp8_ops:,} FP8 and {bf16_ops:,} BF16")
        evidence.append(dict(batch=b, length=k, state=state, uuid=uuid, mode=mode(row["Kernel Name"]),
                             grid=[int(x) for x in re.findall(r"\d+", row["Grid Size"])],
                             cluster_size=int(row["launch__cluster_size"]), fp8_tensor_flops=fp8_ops,
                             bf16_tensor_flops=bf16_ops, l2_read_bytes=32 * int(row["lts__t_sectors_op_read.sum"]),
                             dram_read_bytes=int(row["dram__bytes_read.sum"]),
                             dram_write_bytes=int(row["dram__bytes_write.sum"])))
    if not evidence or len({r["uuid"] for r in evidence}) != 1:
        raise ValueError("the counter sweep must match one B200")
    doc = dict(rows=evidence, source_sha256=sha(csv_path), log_sha256=sha(log))
    return dict(doc, id=digest(doc))


def only_kernel(stages, token):
    identified, = [s for s in stages if token in s["kernel"]]
    return identified


def memory_scale(profile, probe, hardware):
    streams = defaultdict(list)
    for r in probe["rows"]:
        b, k = r["batch"], r["length"]
        if b < 4 or k < 1400:
            continue
        case = bf16.spec_shape(spec(b, k, state="cold"))
        traffic = fp8.traffic(case, hardware, profile["cache"])
        plan, _ = bf16._plan(case, hardware, profile, profile["dispatch"][str(b)], traffic)
        rates = {r.id: r.rate_per_us for r in plan.resources}
        services = {op.id: op.demand.quantity / (rates[op.demand.resource] or 1.) for op in plan.ops}
        streaming = max(services["hbm"], services["l2"])
        if streaming <= services["compute"]:
            raise ValueError("cold calibration row is not memory limited")
        observed = median(r["times_us"]["cold"]) - services.get("tail", 0.) - services["ready"]
        streams[b].append((streaming, observed))
    ratios = [(y2 - y1) / (x2 - x1) for points in streams.values()
              for (x1, y1), (x2, y2) in zip(sorted(points), sorted(points)[1:]) if x2 - x1 >= 1.]
    scale = median(ratios)
    if not .4 < scale < 1.5:
        raise ValueError("FP8 stream sweep is inconsistent with the shared B200 service")
    return scale


def build(survey, probe, counter_data, writers, hardware):
    if (probe["eviction"], probe["sampling"]) != ("read", "balanced_same_graph"):
        raise ValueError("FP8 calibration requires balanced read-only controls")
    dispatch = {}
    proof = {str(r["batch"]): r["cluster_size"] for r in counter_data["rows"]}
    for row in survey:
        stage, = row["stages"]
        batch = row["b"]
        stage_mode = mode(stage["kernel"])
        launch = stage["launch"]
        if str(batch) not in proof:
            continue
        entry = dict(mode=stage_mode, kernel=stage["kernel"], grid=launch["grid"], block=launch["block"],
                     cluster_size=proof[str(batch)], shared_memory=launch["shared memory"],
                     registers=launch["registers per thread"])
        if dispatch.setdefault(str(batch), entry) != entry:
            raise ValueError("FP8 dispatch changes with actual KV length")

    grouped = defaultdict(dict)
    for r in counter_data["rows"]:
        card = dispatch[str(r["batch"])]
        if (card["grid"], card["mode"], card["cluster_size"]) != (r["grid"], r["mode"], r["cluster_size"]):
            raise ValueError("FP8 counter launch differs from the survey")
        grouped[r["batch"], r["length"]][r["state"]] = r
    overhead, occupancy = [], []
    for states in grouped.values():
        warm, cold = states["warm"], states["cold"]
        cold_bytes = cold["dram_read_bytes"]
        saved = cold_bytes - warm["dram_read_bytes"]
        if saved >= 1_000_000:
            overhead.append((cold["l2_read_bytes"] - warm["l2_read_bytes"]) / saved)
        if .1 * cold_bytes < warm["dram_read_bytes"] < .9 * cold_bytes < .9 * hardware["inventory"]["l2_bytes"]:
            occupancy.append(saved)
    if not overhead or not occupancy:
        raise ValueError("insufficient FP8 warm/cold counter contrast")

    readiness, shells = [], defaultdict(list)
    for row in probe["rows"]:
        times = row["times_us"]
        if 256 <= row["length"] <= 1536:
            readiness.append(median(c - a for c, a in zip(times["cold"], times["after_kv_write"], strict=True)))
        if row["length"] <= bf16.PAGE:
            b = row["batch"]
            launch_mode = dispatch[str(b)]["mode"]
            warm_stream = (b * fp8.PAGE_BYTES) / stream_rate(hardware, "l2", 16384, b * bf16.KV_HEADS)
            shells[launch_mode].append(median(times["warm"]) - warm_stream)
    write = writers["rows"]["fp8"]
    if write.keys() != dispatch.keys():
        raise ValueError("the selected batches must each have writer controls")
    doc = dict(kind="b200_worker_paged_fp8_gqa", base_id=hardware["id"], waves_id=runtime_profile()["id"],
               dispatch=dispatch, shell_us={k: median(v) for k, v in shells.items()},
               update_us={k: only_kernel(v["conditioned"], "reshape_and_cache_flash_kernel")["us"] for k, v in write.items()},
               q_quant_us={k: only_kernel(v["q_quant"], "scaled_fp8_quant")["us"] for k, v in write.items()},
               cache=dict(resident_kv_bytes=int(median(occupancy)), l2_miss_requests_per_byte=max(0., median(overhead)),
                          append_ready_credit_us=max(0., median(readiness))),
               cluster_tail_probe=page_profile()["id"], provenance=dict(paired_core=probe["id"], traffic=counter_data["id"],
                   writers=writers["id"], layout="HND16 E4M3 static tensor scales", vllm="0.32.0"))
    doc["memory_service_scale"] = memory_scale(doc, probe, hardware)
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, fields in {"counters": ("csv", "log", "out"), "build": ("survey", "probe", "evidence", "writers", "out")}.items():
        command = sub.add_parser(action)
        for field in fields:
            command.add_argument(field, type=Path)
    a = parser.parse_args()
    if a.action == "counters":
        result = counters(a.csv, a.log)
    else:
        result = build(json.loads(a.survey.read_text()), verified(a.probe), verified(a.evidence), verified(a.writers), load_resource())
        result["provenance"]["survey_sha256"] = sha(a.survey)
        result["id"] = digest({k: v for k, v in result.items() if k != "id"})
    persist(a.out, result)
