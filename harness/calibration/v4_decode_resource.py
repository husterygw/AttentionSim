"""Build a fixed FlashMLA head64 resource profile from component-level probes."""

import argparse
import csv
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4 import decode as model
from attention_sim.hardware.resource import load_resource
from harness.native import persist, sha
from harness.validation.mla_eval import verified
from harness.validation.v4_decode import fit


METRICS = {
    "hbm_read_bytes": "dram__bytes_read.sum",
    "hbm_write_bytes": "dram__bytes_write.sum",
    "l2_read_sectors": "lts__t_sectors_op_read.sum",
    "l2_write_sectors": "lts__t_sectors_op_write.sum",
    "bf16_flops": "sm__ops_path_tensor_src_bf16_dst_fp32.sum",
    "fp8_path_flops": "sm__ops_path_tensor_src_fp4_fp6_fp8_dst_fp32.sum",
}


def counters(source, log):
    lines = (line for line in source.read_text().splitlines() if line.startswith('"'))
    measurements = []
    for event in csv.DictReader(lines):
        if not event["ID"]:
            continue
        kernel = event["Kernel Name"]
        stage = "main" if "flash_fwd_splitkv_mla_fp8_sparse_kernel" in kernel else "combine"
        if stage == "combine" and "flash_fwd_mla_combine_kernel" not in kernel:
            raise ValueError("unexpected kernel in the counter capture")
        grid = [int(event[f"launch__grid_dim_{axis}"]) for axis in "xyz"]
        measurements.append(dict(stage=stage, grid=grid, **{k: int(event[v].replace(",", "")) for k, v in METRICS.items()}))
    markers = list(dict.fromkeys(tuple(line.split()[1:]) for line in log.read_text().splitlines()
                                 if line.startswith("counter ")))
    rows, cursor = [], 0
    for variant, batch, past, cache, _ in markers:
        work = model.geometry(model.Decode(variant, (int(past),) * int(batch)), 148)
        count = 1 if work.dispatch == "direct" else 2
        stages = measurements[cursor:cursor + count]
        if [s["stage"] for s in stages] != (["main"] if count == 1 else ["main", "combine"]):
            raise ValueError("counter order differs from the native decode dispatch")
        if stages[0]["grid"] != list(work.main_grid(148)) or (
                count == 2 and stages[1]["grid"] != list(work.combine_grid)):
            raise ValueError("counter launch grid differs from the native decode dispatch")
        rows.append(dict(variant=variant, batch=int(batch), past=int(past), cache=cache, stages=stages))
        cursor += count
    if not rows or cursor != len(measurements):
        raise ValueError("counter capture does not match the logged probe sequence")
    body = dict(source_sha256=sha(source), uuid=markers[0][-1], l2_sector_bytes=32, rows=rows)
    return dict(body, id=digest(body))


def validate_counters(evidence, hardware):
    sm = hardware["inventory"]["sm_count"]
    checked = set()
    hbm_by_shape = {}
    for row in evidence["rows"]:
        work = model.geometry(model.Decode(row["variant"], (row["past"],) * row["batch"]), sm)
        main, *combine = row["stages"]
        payload = model.traffic(work)
        if (main["bf16_flops"] != payload["issued_bf16_flops"] or main["fp8_path_flops"]
                or any(c["bf16_flops"] or c["fp8_path_flops"] for c in combine)):
            raise ValueError("unexpected Tensor Core precision or tile work")
        if combine and work.partials:
            actual = evidence["l2_sector_bytes"] * combine[0]["l2_read_sectors"]
            expected = payload["split_partial_bytes"]
            # Request sectors can be replayed by the memory pipeline.
            if not .9 * expected <= actual <= 1.5 * expected:
                raise ValueError("combine L2 reads differ from the FP32 partial layout")
        checked.add(work.route)
        key = row["variant"], row["batch"], row["past"]
        hbm_by_shape.setdefault(key, {})[row["cache"]] = main["hbm_read_bytes"]
    increases = sum(s["cold"] > s["hot"] for s in hbm_by_shape.values() if "cold" in s)
    if checked != {"swa", "hca_direct", "hca_split"} or increases < 6:
        raise ValueError("counter evidence lacks the required routes or cold-memory controls")


def overlap_samples(stages):
    main, combine = stages["main"], stages["combine"]
    return [max(0., start + duration - merge) for start, duration, merge in zip(
        main["starts_us"], main["samples_us"], combine["starts_us"], strict=True)]


def build(probes, evidence):
    data, counter_data = verified(probes), verified(evidence)
    hardware = load_resource()
    sm = hardware["inventory"]["sm_count"]
    validate_counters(counter_data, hardware)
    x, y, first_miss = [], [], []
    combine_x, combine_y, overlap, empty_overlap, empty_tail = [], [], [], [], []
    for row in data["rows"]:
        work = model.geometry(model.Decode(row["variant"], tuple(row["past"])), sm)
        if list(work.splits) != row["splits"]:
            raise ValueError("split schedule differs from native calibration")
        stages = row["states"]["hot"]
        launch = {k: s["launch"]["grid"] for k, s in stages.items()}
        expected = {"main": list(work.main_grid(sm))}
        if work.combine_grid:
            expected["combine"] = list(work.combine_grid)
        if launch != expected:
            raise ValueError("launch differs from native calibration")
        _, l2, _, _, merge = model.memory_terms(work, hardware, "hot")
        x.append([int(work.dispatch == "direct"), int(work.dispatch == "split"), work.critical_tiles - 1, l2])
        y.append(stages["main"]["us"])
        if "cold" in row["states"]:
            _, _, hbm, _, _ = model.memory_terms(work, hardware, "cold")
            first_miss.append(row["states"]["cold"]["main"]["us"] - stages["main"]["us"] - hbm)
        if "combine" in stages:
            offsets = overlap_samples(stages)
            tails = [t - o for t, o in zip(stages["combine"]["samples_us"], offsets, strict=True)]
            if work.partials:
                overlap.append(median(offsets))
                combine_x.append([1, max(work.splits) - 1, merge])
                combine_y.append(median(tails))
            else:
                empty_overlap.append(median(offsets))
                empty_tail.append(median(tails))
    main = dict(zip(("direct_setup_us", "split_setup_us", "tile_us", "l2_service_ratio"), fit(x, y), strict=True))
    main["first_miss_us"] = max(0., median(first_miss))
    combine = dict(zip(("setup_us", "per_split_us", "l2_service_ratio"), fit(combine_x, combine_y), strict=True))
    combine.update(pdl_overlap_us=median(overlap), empty_overlap_us=median(empty_overlap), empty_tail_us=median(empty_tail))
    body = dict(kind="b200_v4_decode_resource", base_id=hardware["id"], main=main, combine=combine,
                provenance=dict(stage_probes=data["id"], counters=counter_data["id"]))
    return dict(body, id=digest(body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action, args in (("counters", ("csv", "log", "out")), ("build", ("probes", "evidence", "out"))):
        command = sub.add_parser(action)
        for arg in args:
            command.add_argument(arg, type=Path)
    a = p.parse_args()
    persist(a.out, counters(a.csv, a.log) if a.action == "counters" else build(a.probes, a.evidence))
