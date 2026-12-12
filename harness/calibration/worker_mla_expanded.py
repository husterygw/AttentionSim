"""Fit BF16 expanded MLA stage services from detached, same-backend probes."""

import argparse
from collections import defaultdict
import csv
from itertools import combinations
from pathlib import Path
import re

import numpy as np

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.mla import worker_expanded as mla
from attention_sim.hardware.resource import load_resource
from attention_sim.schedules.mla_chunk import history_chunks
from harness.collect.worker_mla_expanded import grouped, label
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def fit(rows):
    x, target = map(np.array, zip(*rows, strict=True))
    scale = np.maximum(target, 3.)
    weighted_x = x / scale[:, None]
    weighted_y = target / scale
    best = (float("inf"), None)
    for size in range(1, x.shape[1] + 1):
        for indices in combinations(range(x.shape[1]), size):
            coefficients = np.linalg.lstsq(weighted_x[:, indices], weighted_y, rcond=None)[0]
            if (coefficients < 0).any():
                continue
            candidate = np.zeros(x.shape[1])
            candidate[list(indices)] = coefficients
            error = float(np.linalg.norm(weighted_x @ candidate - weighted_y))
            if error < best[0]:
                best = (error, candidate.tolist())
    if best[1] is None:
        raise ValueError("no nonnegative physical service fit")
    return best[1]


def counter_evidence(csv_path, log):
    hardware = load_resource()
    labels = [list(map(int, line.split()[1:])) for line in log.read_text().splitlines() if line.startswith("counter ")]
    with csv_path.open() as f:
        raw = [r for r in csv.DictReader(line for line in f if line.startswith('"')) if r["ID"]]
    observations = []
    i = 0
    for b, q, p, count in labels:
        chunks = history_chunks(b, p, mla.WORKSPACE, mla.PAGE) if p else []
        if len(chunks) != count:
            raise ValueError("FA4 counter geometry disagrees with vLLM workspace plan")
        for segment, lengths in [("current", [q] * b)] + [("history", c["lengths"]) for c in chunks]:
            measured = raw[i]
            i += 1
            actual_grid = [int(x) for x in re.findall(r"\d+", measured["Grid Size"])]
            actual_flops = int(measured["sm__ops_path_tensor_src_bf16_dst_fp32.sum"])
            g = mla.attention_work(q, lengths, hardware, causal=segment == "current")
            if actual_grid != g["grid"] or actual_flops != g["issued_flops"]:
                raise ValueError(f"FA4 launch or Tensor counter disagrees with {b, q, p, segment}")
            observations.append(dict(batch=b, query=q, past=p, segment=segment, lengths=lengths, grid=actual_grid,
                                     issued_flops=actual_flops, l2_read_bytes=32 * int(measured["lts__t_sectors_op_read.sum"]),
                                     dram_read_bytes=int(measured["dram__bytes_read.sum"])))
    if not observations or i != len(raw):
        raise ValueError("unexpected number of FA4 counter records")
    doc = dict(rows=observations, log_sha256=sha(log), csv_sha256=sha(csv_path))
    return dict(doc, id=digest(doc))


def match(predicted, observed):
    pairs = []
    for stage, measured in zip(predicted, grouped(observed), strict=True):
        if (stage["kind"], stage["segment"], stage["index"]) != measured["key"]:
            raise ValueError(f"MLA stage boundary differs: {stage['kind'], stage['segment'], stage['index']} vs {measured['key']}")
        actual = measured["members"]
        if stage["kind"] == "attention" and (len(actual) != 1 or actual[0]["launch"]["grid"] != stage["geometry"]["grid"]):
            raise ValueError(f"FA4 grid differs from the resource plan: {stage['geometry']['grid']} vs {actual}")
        pairs.append((stage, actual))
    return pairs


def build(first, history, counters, hardware, pilot):
    existing = read_profile("mla_chunk.json")
    grid = existing["gemm_grid"][str(mla.HEADS)]
    metrics = defaultdict(list)
    for evidence in (first, history):
        for r in evidence["rows"]:
            c = mla.Prefill(r["batch"], r["query"], r["past"], r["workspace"], "forward_mha")
            expected, chunks = mla.recipe(c, hardware, grid)
            if chunks != r["chunks"]:
                raise ValueError("P32 history segmentation differs from detached vLLM metadata")
            for stage, actual in match(expected, label(r["stages"], len(chunks))):
                metrics[stage["key"]].append((stage["features"], sum(e["us"] for e in actual)))
            writer, = [e for e in r["writer"] if "concat_and_cache_mla_kernel" in e["kernel"]]
            metrics["writer"].append(((1., c.batch * c.query * mla.LATENT_BYTES / 1e6), writer["us"]))
    for r in pilot["rows"]:
        case = r["case"]
        c = mla.Prefill(case["b"], case["q"], case["p"], mla.WORKSPACE, "forward_mha")
        expected, chunks = mla.recipe(c, hardware, grid)
        for sample in r["samples"]:
            if sample["geometry"]["chunks"] != chunks:
                raise ValueError("native pilot history differs from independent planner")
            match(expected, sample["stages"])
    fits = {k: fit(v) for k, v in metrics.items()}
    # The exported GEMM-Sim start and kernel cost are charged once. Fit only
    # the additional worker-view service observed by the same native linear.
    start, bytes_per_mb = fit([((1., output_mb), max(0., observed - gemm))
                               for (_, gemm, output_mb), observed in metrics["projection"]])
    fits["projection"] = [start, 1., bytes_per_mb]
    doc = dict(kind="b200_worker_mla_expanded_bf16", base_id=hardware["id"], services=fits, gemm_grid=grid,
               calibration_counts={k: len(v) for k, v in metrics.items()},
               provenance=dict(first_probe=first["id"], history_probe=history["id"], counters=counters["id"],
                               native_dispatch=pilot["id"], gemm_grid_profile=existing["id"], runtime="vllm 0.32.0 FA4"))
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, fields in {"counters": ("csv", "log", "out"), "build": ("first", "history", "evidence", "pilot", "out")}.items():
        command = sub.add_parser(action)
        for field in fields:
            command.add_argument(field, type=Path)
    a = parser.parse_args()
    profile = (counter_evidence(a.csv, a.log) if a.action == "counters"
               else build(verified(a.first), verified(a.history), verified(a.evidence), load_resource(), verified(a.pilot)))
    persist(a.out, profile)
