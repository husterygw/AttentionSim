"""Measure reference host cost and check the B300 archive's timing boundary."""

import argparse
import json
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from attention_sim.hardware.loader import digest
from attention_sim import Options, predict
from attention_sim.paths.dsa.execute import load_sparse_profile
from attention_sim.hardware.resource import load_resource
from harness.native import persist, sha
from harness.validation.dsa_prefill_core import problem
from harness.validation.dsa_prefill_indexer import ROOT
from harness.validation.dsa_resource import percentiles
from harness.validation.mla_eval import verified

HOST_SHAPES = ((1, 265), (1, 2077), (2, 3593))
MODULE = "harness.validation.dsa_resource_readiness"


def host_case(batch, length, trace):
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    spec = problem(batch, length)
    options = Options(model="resource", trace=trace)
    before = getrusage(RUSAGE_SELF).ru_maxrss
    predict(spec, options=options)
    cpu_ms, wall_ms = [], []
    for _ in range(7):
        cpu = process_time_ns()
        wall = perf_counter_ns()
        prediction = predict(spec, options=options)
        wall_ms.append((perf_counter_ns()-wall)/1e6)
        cpu_ms.append((process_time_ns()-cpu)/1e6)
        if prediction["status"] != "estimated":
            raise ValueError(prediction)
        trace_rows = prediction["attention_resources"].get("trace", ())
        trace_stats = dict(intervals=len(trace_rows), json_bytes=len(json.dumps(trace_rows).encode()) if trace else 0)
        del prediction, trace_rows
    return dict(shape=[batch, length], trace=trace, cpu_core=core, cpu_ms=percentiles(cpu_ms), wall_ms=percentiles(wall_ms),
                peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, peak_rss_before_kib=before,
                trace_stats=trace_stats)


def host_report():
    rows = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for batch, length in HOST_SHAPES:
        for trace in (0, 1):
            output = subprocess.check_output([sys.executable, "-B", "-m", MODULE, "case",
                                              str(batch), str(length), str(trace)], text=True, env=env)
            rows.append(json.loads(output))
    cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    profile = load_sparse_profile(load_resource())
    doc = dict(cpu=cpu, python=sys.version.split()[0], sparse_profile_id=profile["id"],
               measurement="one warmup and seven CPU predictions per isolated single-core process; shape-only, no GPU", rows=rows)
    return dict(doc, id=digest(doc))


def archive_report(lock, workspace):
    import pyarrow.parquet as parquet

    frozen = verified(lock)
    root = workspace / "aiconfigurator/aic-core/src/aiconfigurator_core/systems/data"
    relative = Path("sparse_attention/vllm/0.24.0/dsa_context_module_perf.parquet")
    paths = dict(b200=root/"b200_sxm"/relative, b300=root/"b300_sxm"/relative,
                 dense=workspace/"ops_simu/data/attention/calibration/b300_sxm/vllm/0.24.0/context_attention_perf.parquet",
                 msa=workspace/"ops_simu/data/msa/calibration/b300_sxm/vllm/0.24.0/msa_context_module_perf.parquet")
    sources = {}
    times = {}
    for name, path in paths.items():
        table = parquet.read_table(path)
        sources[name] = dict(path=str(path.relative_to(workspace)), sha256=sha(path), rows=table.num_rows,
                             versions=sorted(table["version"].unique().to_pylist()),
                             operators=sorted(table["op_name"].unique().to_pylist()),
                             duration_fields=[column for column in table.column_names if "latency" in column])
        if name in ("b200", "b300"):
            if sources[name]["operators"] != ["dsa_context_module"]:
                raise ValueError(f"unexpected DSA archive operator in {path}")
            selected = {}
            for row in table.to_pylist():
                if (row["model"], row["tp_size"], row["num_heads"], row["step"], row["mla_dtype"],
                        row["kv_cache_dtype"], row["gemm_type"], row["kernel_source"]) == (
                    "deepseek-ai/DeepSeek-V3.2", 1, 128, 0, "bfloat16", "bfloat16", "bfloat16", "FLASHMLA_SPARSE",
                ):
                    selected.setdefault((row["batch_size"], row["isl"]), []).append(row["latency"])
            times[name] = {key: median(samples) for key, samples in selected.items()}
    paired = times["b200"].keys() & times["b300"].keys()
    overlap = times["b300"].keys() & {tuple(row["shape"]) for row in frozen["native"]}
    scales = target_snapshot()
    doc = dict(forecast_id=frozen["id"], archive_boundary="whole attention module from hidden states",
               forecast_boundary="prepared BF16 sparse core including remap", prepared_core_match=False,
               paired_bf16_tp1_module_shapes=len(paired), b300_module_shape_overlap=[list(x) for x in sorted(overlap)],
               module_ratio_b300_to_b200=percentiles([times["b300"][s]/times["b200"][s] for s in paired]),
               sources=sources, target_specs=scales)
    return dict(doc, id=digest(doc))


def target_snapshot():
    path = ROOT / "configs/migration/dsa_sm100_targets.json"
    snapshot = json.loads(path.read_text())
    return dict(snapshot_sha256=sha(path), inventories=snapshot["inventories"], targets=snapshot["targets"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("host").add_argument("out", type=Path)
    archive = subs.add_parser("archive")
    archive.add_argument("freeze", type=Path)
    archive.add_argument("out", type=Path)
    archive.add_argument("--workspace", type=Path, default=ROOT.parent)
    case = subs.add_parser("case")
    for field in ("batch", "length", "trace"):
        case.add_argument(field, type=int)
    args = parser.parse_args()
    if args.action == "host":
        persist(args.out, host_report())
    elif args.action == "archive":
        persist(args.out, archive_report(args.freeze, args.workspace))
    else:
        print(json.dumps(host_case(args.batch, args.length, bool(args.trace))))
