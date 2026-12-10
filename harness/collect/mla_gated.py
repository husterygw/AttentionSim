"""Time native K3 forward and attribute the kernels actually replayed in its graph."""

import argparse
import json
import tempfile
from pathlib import Path
from statistics import median
import torch
import vllm
import flashinfer
from attention_sim.hardware.loader import digest
from benchmarks.flashinfer import mla_gated as bench
from benchmarks.flashinfer.mla import samples
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def trace(graph, folder):
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        graph.replay()
        torch.cuda.synchronize()
    dest = folder / "trace.json"
    prof.export_chrome_trace(str(dest))
    events = sorted(
        (
            e
            for e in json.loads(dest.read_text())["traceEvents"]
            if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
        ),
        key=lambda e: e["ts"],
    )
    return [
        dict(
            name=e["name"],
            stream=e["args"].get("stream"),
            us=e["dur"],
            ts=e["ts"] - events[0]["ts"],
            grid=e["args"].get("grid"),
        )
        for e in events
    ]


def capture(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def union_us(events):
    """Length of occupied device-time intervals, including overlapping PDL kernels."""
    end = 0.0
    total = 0.0
    for e in sorted(events, key=lambda e: e["ts"]):
        right = e["ts"] + e["us"]
        total += max(0.0, right - max(end, e["ts"]))
        end = max(end, right)
    return total


def timeline(case, stages):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        signature = {
            s: [e["name"] for e in trace(capture(fn), folder)]
            for s, fn in stages.items()
        }
        graph = capture(case.run)
        fractions = []
        timelines = []
        for _ in range(3):
            events = trace(graph, folder)
            main = [s for s in stages if s != "gate_proj"]
            expected = [(s, name) for s in main for name in signature[s]]
            # CUDA graph replay may overlap the two initial branches, preserving branch order.
            gate = signature.get("gate_proj", [])
            names = [e["name"] for e in events]
            if gate:
                candidates = [i for i in range(len(names)) if names[i] == gate[0]]
                for begin in candidates:
                    sid = events[begin]["stream"]
                    ids = [
                        i
                        for i in range(begin, len(names))
                        if events[i]["stream"] == sid
                    ][: len(gate)]
                    if [names[i] for i in ids] == gate and [
                        n for i, n in enumerate(names) if i not in ids
                    ] == [n for s, n in expected]:
                        break
                else:
                    raise ValueError(("gate trace mismatch", names, signature))
            else:
                ids = []
            rem = iter(expected)
            for i, e in enumerate(events):
                if i in ids:
                    e["stage"] = "gate_proj"
                else:
                    s, n = next(rem)
                    if n != e["name"]:
                        raise ValueError(("kernel mismatch", n, e))
                    e["stage"] = s
            if next(rem, None) is not None:
                raise ValueError("incomplete graph")
            wall = max(e["ts"] + e["us"] for e in events)
            fr = {
                s: union_us([e for e in events if e["stage"] == s]) / wall
                for s in stages
            }
            fr["projected_body"] = (
                union_us(
                    [
                        e
                        for e in events
                        if e["stage"] in ("q_absorb", "pack_cache", "core", "v_up")
                    ]
                )
                / wall
            )
            if gate:
                gate_us = union_us([e for e in events if e["stage"] == "gate_proj"])
                main_us = union_us([e for e in events if e["stage"] != "gate_proj"])
                fr["gate_overlap"] = (gate_us + main_us - union_us(events)) / wall
            fractions.append(fr)
            timelines.append(events)
    return dict(
        fraction={s: median(r[s] for r in fractions) for s in fractions[0]},
        timelines=timelines,
    )


def collect(lock, out, work):
    lock = verified(lock)
    meta = dict(
        forecast_id=lock["id"],
        torch=torch.__version__,
        vllm=vllm.__version__,
        flashinfer=flashinfer.__version__,
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        layer_sha=sha(
            __import__(
                bench.MultiHeadLatentAttention.__module__, fromlist=[""]
            ).__file__
        ),
        harness_sha=sha(__file__),
        fixture_sha=sha(bench.__file__),
    )
    rows = []
    with bench.runtime() as cfg:
        last = None
        for idx, r in enumerate(lock["rows"]):
            b, h, k = r["shape"]
            target = work / digest(meta) / f"{idx}.json"
            if target.exists():
                rows.append(verified(target)["row"])
                continue
            if h != last:
                torch.manual_seed(20025 + h)
                op = bench.layer(cfg, h)
                last = h
            torch.manual_seed(202512 + idx)
            case = bench.Case(cfg, op, b, k)
            with case.context():
                numerics = case.verify()
                stages = case.stages()
                times = {
                    s: samples(fn) for s, fn in dict(module=case.run, **stages).items()
                }
                graph = timeline(case, stages)
            row = dict(
                shape=[b, h, k],
                numerics=numerics,
                samples_us=times,
                graph=graph,
                attention_backend=op.attn_backend.get_name(),
            )
            payload = dict(row=row)
            persist(target, dict(payload, id=digest(payload)))
            rows.append(row)
            print(idx + 1, r["shape"], "module us", median(times["module"]), flush=True)
    doc = dict(**meta, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("lock", "out", "work"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    collect(a.lock, a.out, a.work)
