"""Freeze P32 MLA launch and overlap services from detached B200 evidence."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import worker_fp8 as worker_mla_fp8
from attention_sim.hardware.resource import load_resource
from attention_sim.paths.mla.worker_bf16 import BATCHES, memory_terms, merge_features, work
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def counter_evidence(csv_path, log, *, fp8=False):
    labels = [line.split()[1:] for line in log.read_text().splitlines() if line.startswith("counter ")]
    with csv_path.open() as f:
        raw = [r for r in csv.DictReader(line for line in f if line.startswith('"')) if r["ID"]]
    groups = []
    for row in raw:
        name = row["Kernel Name"]
        fp8_metric = "sm__ops_path_tensor_src_fp4_fp6_fp8_dst_fp32.sum"
        bf16_metric = "sm__ops_path_tensor_src_bf16_dst_fp32.sum"
        stage = dict(kernel=name, grid=[int(x) for x in re.findall(r"\d+", row["Grid Size"])],
                     dram_read=int(row["dram__bytes_read.sum"]), dram_write=int(row["dram__bytes_write.sum"]),
                     l2_read=32 * int(row["lts__t_sectors_op_read.sum"]), l2_write=32 * int(row["lts__t_sectors_op_write.sum"]),
                     tensor_flops=int(row[fp8_metric if fp8 else bf16_metric]),
                     cluster_size=int(row["launch__cluster_size"]))
        if fp8:
            stage["bf16_tensor_flops"] = int(row[bf16_metric])
        if "fmhaReduction" in name:
            groups[-1].append(stage)
        elif "PagedKvDenseP32" in name and "ForGen" in name:
            groups.append([stage])
        else:
            raise ValueError(f"unexpected profiled MLA kernel {name}")
    if not groups or len(labels) % len(groups):
        raise ValueError("Nsight launches do not align with case markers")
    sequence = labels[:len(groups)]
    if len({s[-1] for s in sequence}) != 1 or labels != sequence * (len(labels) // len(groups)):
        raise ValueError("counter replay changed sequence or device")
    results = [dict(batch=int(b), length=int(k), state=s, uuid=gpu, stages=v)
               for (b, k, s, gpu), v in zip(sequence, groups, strict=True)]
    doc = dict(rows=results, csv_sha256=sha(csv_path), log_sha256=sha(log))
    return dict(doc, id=digest(doc))


def card(stages, *, fp8=False):
    main = stages[0]
    name = main["kernel"]
    external = "GmemSep" in name
    tiles = re.search(r"Q(\d+)Kv(\d+)", name)
    dtype = "E4m3" if fp8 else "Bfloat16"
    if tiles is None or f"Qkv{dtype}OBfloat16HQk576HV512" not in name or len(stages) != 1 + external:
        raise ValueError(f"unexpected {dtype} absorbed MLA kernel bundle: {stages}")
    q_tile, kv_tile = map(int, tiles.groups())
    v_split = "VPerCta256" in name and not external
    return dict(mode="separate" if external else "internal_split_v" if v_split else "internal_full_v",
                main_kernel=name, main_block=main["launch"]["block"], partners=2 if external else 1,
                v_parts=2 if v_split else 1, reducer_kernel=stages[1]["kernel"] if external else None,
                reducer_block=stages[1]["launch"]["block"] if external else None, q_tile=q_tile, kv_tile=kv_tile)


def geometry(qty, launch):
    return [qty["grid"], qty["reducer_grid"]] if launch["partners"] == 2 else [qty["grid"]]


def build(probes, counters, dispatch_probe, hardware, *, fp8=False, readiness=None):
    sm = hardware["inventory"]["sm_count"]
    issued = worker_mla_fp8.work if fp8 else work
    traffic = worker_mla_fp8.memory_terms if fp8 else memory_terms
    launches, primitive = {}, defaultdict(list)
    for r in probes["rows"]:
        b, k = r["batch"], r["length"]
        if not r["reference"]["within_reference_tolerance"]:
            raise ValueError("independent MLA numerical validation failed")
        for stages in r["states"].values():
            launch = card(stages, fp8=fp8)
            if launches.setdefault(b, launch) != launch:
                raise ValueError(f"launch varies with KV length at batch {b}")
            if geometry(issued(b, k, launch, sm), launch) != [s["launch"]["grid"] for s in stages]:
                raise ValueError(f"independent profiler disagrees with split geometry at {b, k}")
        primitive[launch["mode"]].append(r)

    for row in dispatch_probe["rows"]:
        batch = row["case"]["b"]
        for observed, (step,) in zip(row["decode_pages"], row["samples"], strict=True):
            graph_batch = observed["graph_batch"]
            tag = launches[graph_batch]
            qty = issued(graph_batch, row["case"]["p"] + 1, tag, sm)
            timeline = step["core"]["timeline"]
            if card(timeline, fp8=fp8) != tag or [s["launch"]["grid"] for s in timeline] != geometry(qty, tag):
                raise ValueError(f"independent and native launch disagree at {batch}")

    read_ratios, write_ratios, reducer_ratios = defaultdict(list), [], []
    for r in counters["rows"]:
        tag = launches[r["batch"]]
        qty = issued(r["batch"], r["length"], tag, sm)
        stage = r["stages"][0]
        if (stage["tensor_flops"] != qty["issued_tensor_flops"] or (fp8 and stage["bf16_tensor_flops"] != 0) or
            [s["grid"] for s in r["stages"]] != geometry(qty, tag)):
            raise ValueError(f"counter evidence disagrees with MLA issued work at {r['batch'], r['length']}")
        if r["state"] == "cold":
            read_ratios[tag["mode"]].append(stage["l2_read"] / qty["l2_operands_bytes"])
        if qty["reducer_grid"]:
            reducer = r["stages"][1]
            write_ratios.append(stage["l2_write"] / qty["partial_read_bytes"])
            reducer_ratios.append((reducer["l2_read"] + reducer["l2_write"]) / (qty["partial_read_bytes"] + qty["output_write_bytes"]))

    main, merge_xy, merge_wait = {}, [], []
    for mode, rows in primitive.items():
        levels = dict(l2_read_per_operand=median(read_ratios[mode]))
        if mode == "separate":
            levels["main_partial_write_ratio"] = median(write_ratios)
        warm_shell = median(r["states"]["warm"][0]["us"] for r in rows if r["length"] <= 95)
        depth = []
        bandwidth = []
        observations = []
        for r in rows:
            b, length = r["batch"], r["length"]
            tag = launches[b]
            qty = issued(b, length, tag, sm)
            first = issued(b, 1, tag, sm)
            warm = r["states"]["warm"][0]["us"]
            cold = r["states"]["cold"][0]["us"]
            append = r["states"]["after_kv_write"][0]["us"]
            memory = traffic(qty, first, tag, hardware, levels, "cold")
            l2 = memory["steady_l2_bytes"] / memory["l2_rate"]
            hbm = memory["hbm_bytes"] / memory["hbm_rate"]
            extra_tiles = qty["max_serial_tiles"] - 1
            if extra_tiles:
                depth.append(max(0., warm - warm_shell) / extra_tiles)
            elif l2 > .15:
                bandwidth.append((l2, max(0., warm - warm_shell)))
            observations.append((length, extra_tiles, l2, hbm, cold - warm, cold - append))
            if qty["reducer_grid"]:
                appended = r["states"]["after_kv_write"][1]["us"]
                merge_xy.append((merge_features(qty, sm), appended))
                merge_wait.extend(r["states"][s][1]["us"] - appended for s in ("warm", "cold"))

        step = median(depth) if depth else 0.
        if not bandwidth:
            raise ValueError(f"no measured warm-stream contrast for {mode}")
        l2_exposed = max(0., min(1., sum(a * b for a, b in bandwidth) / sum(a*a for a, _ in bandwidth)))
        ready = []
        overlapped = []
        credits = []
        for k, extra, l2, hbm, cold_delta, append_credit in observations:
            warm_body = max(step * extra, l2 * l2_exposed)
            ready_delta = cold_delta - max(0., hbm - warm_body)
            if k <= 319:
                ready.append(ready_delta)
            if extra:
                overlapped.append(ready_delta)
            if k <= 1535:
                credits.append(append_credit)
        ready_start = median(ready)
        main[mode] = dict(levels, warm_shell_us=warm_shell, steady_tile_us=step, exposed_l2_fraction=l2_exposed,
                          cold_ready_us=ready_start, append_ready_credit_us=max(0., median(credits)),
                          cold_overlap_us=max(0., ready_start - median(overlapped)) if overlapped else 0.)

    x, y = zip(*merge_xy, strict=True)
    fit = np.linalg.lstsq(x, y, rcond=None)[0].tolist()
    if any(v < 0 for v in fit):
        raise ValueError("the detached MLA merge data did not support positive physical services")
    doc = dict(kind="b200_worker_mla_bf16_p32", base_id=hardware["id"], main=main,
               dispatch={str(b): launches[b] for b in BATCHES},
               merge=dict(service=fit, l2_ratio=median(reducer_ratios), without_append_us=median(merge_wait)),
               update_us={str(b): median(r["writer"]["us"] for r in probes["rows"] if r["batch"] == b) for b in BATCHES},
               provenance=dict(probes=probes["id"], counters=counters["id"], native_dispatch=dispatch_probe["id"],
                               runtime="vllm 0.32.0", layout="BF16 latent 512+64, P32, batch uniform"))
    if fp8:
        doc["kind"] = "b200_worker_mla_fp8_p32"
        doc["provenance"]["layout"] = "E4M3 latent 512+64, BF16 output and partial O, P32, batch uniform"
        doc["query_us"] = {str(b): median(sum(e["us"] for e in r["query"]) for r in probes["rows"] if r["batch"] == b)
                           for b in BATCHES}
    if readiness is not None:
        if not fp8 or (readiness["protocol"], readiness["kv_dtype"]) != ("balanced_read_eviction", worker_mla_fp8.FORMAT):
            raise ValueError("expected the independent E4M3 cache-readiness sweep")
        external = [r for r in primitive["separate"] if r["batch"] in BATCHES]
        seen = {(r["batch"], r["length"]) for r in probes["rows"]}
        for r in readiness["rows"]:
            b, k = r["batch"], r["length"]
            tag = launches[b]
            if ((b, k) in seen or tag["mode"] != "separate" or not r["reference"]["within_reference_tolerance"] or
                any(card(stages, fp8=True) != tag or [s["launch"]["grid"] for s in stages] != geometry(issued(b, k, tag, sm), tag)
                    for stages in r["states"].values())):
                raise ValueError("invalid independent separate-reducer cache sample")
            seen.add((b, k))
            external.append(r)
        cached = main["separate"]
        admission, append, reducer_wait = [], [], []
        for r in external:
            b, k = r["batch"], r["length"]
            tag = launches[b]
            qty, first = issued(b, k, tag, sm), issued(b, 1, tag, sm)
            cold = traffic(qty, first, tag, hardware, cached, "cold")
            appended = traffic(qty, first, tag, hardware, cached, "after_kv_write")
            stream = max(cold["steady_l2_bytes"] * cached["exposed_l2_fraction"] / cold["l2_rate"],
                         cached["steady_tile_us"] * (qty["max_serial_tiles"] - 1))
            cold_body = max(stream, cold["hbm_bytes"] / cold["hbm_rate"])
            after_body = max(stream, appended["hbm_bytes"] / appended["hbm_rate"])
            warm, cold, after = (r["states"][s] for s in ("warm", "cold", "after_kv_write"))
            admission.append(cold[0]["us"] - warm[0]["us"] - (cold_body - stream))
            append.append(cold[0]["us"] - after[0]["us"] - (cold_body - after_body))
            reducer_wait.extend((warm[1]["us"] - after[1]["us"], cold[1]["us"] - after[1]["us"]))
        cached.update(cold_ready_us=max(0., median(admission)), append_ready_credit_us=max(0., median(append)))
        doc["merge"]["without_append_us"] = max(0., median(reducer_wait))
        doc["provenance"]["cache_readiness"] = readiness["id"]
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, fields in {"counters": ("csv", "log", "out"), "build": ("probes", "evidence", "dispatch", "out")}.items():
        command = sub.add_parser(action)
        command.add_argument("--fp8", action="store_true")
        if action == "build":
            command.add_argument("--readiness", type=Path)
        for field in fields:
            command.add_argument(field, type=Path)
    a = p.parse_args()
    result = (counter_evidence(a.csv, a.log, fp8=a.fp8) if a.action == "counters"
              else build(verified(a.probes), verified(a.evidence), verified(a.dispatch), load_resource(), fp8=a.fp8,
                         readiness=verified(a.readiness) if a.readiness else None))
    persist(a.out, result)
