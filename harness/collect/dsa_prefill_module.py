"""Measure native eager forward or full CUDA graph on the frozen first-prompt suite."""

import argparse
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import vllm

from attention_sim.hardware.loader import digest
from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, eager_samples, module
from benchmarks.vllm.dsa_prefill_module import verify
from harness.collect.mla_gated import trace
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def replay(case, mode):
    case.forward()
    torch.cuda.synchronize()
    if mode == "eager":
        return case.forward, SimpleNamespace(replay=case.forward)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = case.forward()
    for _ in range(3):
        graph.replay()

    def run():
        graph.replay()
        return output

    return run, graph


def dispatch(events, mode):
    names = [e["name"].lower() for e in events]
    sparse = any("sparse_attn_fwd" in s for s in names)
    dense = any("flash_fwd" in s for s in names)
    masked = any("scatter_topk" in s for s in names)
    scan = any("mqa_logits" in s for s in names)
    select = any(
        "topkperrow" in s or "top_k_per_row" in s or "topk" in s and "prefill" in s
        for s in names
    )
    if sparse == dense or (masked and not dense) or select != scan:
        raise ValueError(("unexpected native kernels", names))
    route = "sparse_mqa" if sparse else ("masked_mha" if masked else "dense_mha")
    return dict(
        main=route, indexer="gather_logits_topk" if scan else "skipped", graph_mode=mode
    )


def collect(lock, out, work):
    frozen = verified(lock)
    meta = dict(
        forecast_id=frozen["id"],
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
        native=sha(module.native.__file__),
        collector=sha(__file__),
    )
    rows = []
    with module.runtime() as cfg, TemporaryDirectory() as tmp:
        runner = Runner(cfg)
        for f in frozen["rows"]:
            b, n = f["shape"]
            mode = f["mode"]
            dest = work / digest(meta) / f"{b}-{n}-{mode}.json"
            if dest.exists():
                rows.append(verified(dest))
                continue
            c = Case(runner, b, n, frozen.get("seed", 41957) + 31 * b + n)
            with c.context(mode):
                run, graph = replay(c, mode)
                # Both modes use single-forward events. A delayed start allows the CPU
                # to queue an eager forward; FULL submits one pre-captured graph.
                times = eager_samples(run)
                check = verify(c, run)
                events = trace(graph, Path(tmp))
                route = dispatch(events, mode)
                if route != f["prediction"]["route"]:
                    raise ValueError(("forecast/observed dispatch", b, n, mode, route))
                del run, graph
            row = dict(
                shape=[b, n],
                mode=mode,
                route=route,
                samples_us=times,
                verification=check,
                kernels=events,
            )
            row["id"] = digest(row)
            persist(dest, row)
            rows.append(row)
            print(b, n, mode, round(median(times), 2), flush=True)
    doc = dict(meta, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("lock", "out", "work"):
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    collect(args.lock, args.out, args.work)
