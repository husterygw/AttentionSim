"""Paired AB15 end-to-end decode measurements and in-graph attribution."""

import argparse
import json
import tempfile
from pathlib import Path
from statistics import median
import torch
import vllm
import flashinfer
from attention_sim.hardware.loader import digest
from benchmarks.flashinfer import mla_projected as bench
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_fp8 import environment, quantizer
from harness.collect.mla_measure import launches
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def graph_breakdown(op):
    probes = {
        k: launches(fn)
        for k, fn in (
            ("q_absorb", op.absorb),
            ("v_up", lambda: op.project_values(op.worker_output)),
        )
    }
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.run()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as folder:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            for _ in range(5):
                graph.replay()
            torch.cuda.synchronize()
        dest = Path(folder) / "trace.json"
        prof.export_chrome_trace(str(dest))
        events = sorted(
            (
                e
                for e in json.loads(dest.read_text())["traceEvents"]
                if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
            ),
            key=lambda e: e["ts"],
        )
    if not events or len(events) % 5:
        raise ValueError(
            f"incomplete CUDA graph events: {[(e['name'][:48], e['cat']) for e in events[:18]]}"
        )
    count = len(events) // 5
    fractions = []
    for pos in range(0, len(events), count):
        iteration = events[pos : pos + count]
        names = [e["name"] for e in iteration]
        main = next(i for i, name in enumerate(names) if "HQk576HV512" in name)
        core_ids = [main]
        if main + 1 < len(names) and "fmhaReductionKernel" in names[main + 1]:
            core_ids.append(main + 1)
        durations = {}
        for label, span in (
            ("q_absorb", range(main)),
            ("v_up", range(core_ids[-1] + 1, count)),
        ):
            signatures = [k["name"] for k in probes[label]]
            ids = [i for i in span if names[i] in signatures]
            if [names[i] for i in ids] != signatures:
                raise ValueError(
                    f"unmatched {label} kernels: {names}, expected {signatures}"
                )
            durations[label] = sum(iteration[i]["dur"] for i in ids)
        wall = max(e["ts"] + e["dur"] for e in iteration) - iteration[0]["ts"]
        durations["core"] = sum(iteration[i]["dur"] for i in core_ids)
        fractions.append(
            {k: v / wall for k, v in durations.items()}
            | {"projections": sum(durations[k] for k in probes) / wall}
        )
    timeline = [
        dict(
            name=e["name"],
            grid=e["args"].get("grid"),
            us=e["dur"],
            offset_us=e["ts"] - iteration[0]["ts"],
        )
        for e in iteration
    ]
    return dict(
        fraction={k: median(r[k] for r in fractions) for k in fractions[0]},
        timeline=timeline,
        core_kernels=[timeline[i] for i in core_ids],
        bmm_kernels=probes,
    )


def collect(lock, out, work):
    lock = verified(lock)
    meta = dict(
        forecast_id=lock["id"],
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
        flashinfer=flashinfer.__version__,
        source_sha=sha(__file__),
        operator_sha=sha(bench.__file__),
    )
    rows = []
    with environment():
        quant = quantizer()
        for i, r in enumerate(lock["rows"]):
            modes = {}
            for dtype in ("fp8", "bf16") if i % 2 else ("bf16", "fp8"):
                cp = work / digest(meta) / f"{i}-{dtype}.json"
                if cp.is_file():
                    result = verified(cp)["result"]
                else:
                    torch.manual_seed(27821 + i)
                    op = bench.Decode(*r["shape"], dtype == "fp8", quant)
                    numerics = op.verify()
                    times = {
                        k: samples(fn)
                        for k, fn in (
                            ("q_absorb", op.absorb),
                            ("v_up", lambda: op.project_values(op.worker_output)),
                            ("kv_update", op.write),
                            ("q_prepare", op.prepare),
                            ("core", op.core),
                            ("projected_decode", op.run),
                        )
                    }
                    result = dict(
                        numerics=numerics, samples_us=times, graph=graph_breakdown(op)
                    )
                    del op
                    persist(cp, dict(result=result, id=digest(dict(result=result))))
                modes[dtype] = result
            rows.append(dict(shape=r["shape"], modes=modes))
            print(i + 1, r["shape"], flush=True)
    doc = dict(**meta, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("lock", "out", "work"):
        ap.add_argument(key, type=Path)
    a = ap.parse_args()
    collect(a.lock, a.out, a.work)
