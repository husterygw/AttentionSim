"""Validate the locked indexer boundaries against native B200 decode calls."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median
import numpy as np
import torch
import vllm
from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.vllm import dsa_indexer as bench
from harness.collect.mla_gated import capture, trace
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def graph(case):
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        scan_names = [e["name"] for e in trace(capture(case.scan), folder)]
        topk_names = [e["name"] for e in trace(capture(case.topk), folder)]
        if not scan_names or not topk_names:
            raise ValueError("expected launched scan and Top-K")
        full = capture(case.run)
        times = []
        for _ in range(3):
            events = trace(full, folder)
            if [e["name"] for e in events] != scan_names + topk_names:
                raise ValueError(
                    ("unmatched full trace", events, scan_names, topk_names)
                )
            # Split each replay at the first Top-K kernel start, retaining dispatch gaps.
            split = events[len(scan_names)]["ts"]
            end = max(e["ts"] + e["us"] for e in events)
            times.append(dict(scan=split, topk=end - split, indexer=end))
    return dict(
        median_us={s: median(v[s] for v in times) for s in times[0]},
        replay_us=times,
        scan_kernels=scan_names,
        topk_kernels=topk_names,
        timeline=events,
    )


def ties(cfg, b, n):
    case = bench.Case(cfg, b, n, 671)
    # Invalid columns are strictly larger than every valid logit.
    case.logits.fill_(1024)
    vals = (torch.arange(n, device="cuda") % 7).float()
    case.logits[:, :n].copy_(vals)
    case.out.fill_(-1)
    case.topk()
    ids = case.out.cpu().numpy()
    scores = vals.cpu().numpy()
    count = min(2048, n)
    threshold = np.partition(scores, n - count)[n - count]
    for row in ids:
        valid = row[row != -1]
        if (
            len(set(valid)) != count
            or len(valid) != count
            or min(valid) < 0
            or max(valid) >= n
            or np.min(scores[valid]) < threshold
            or not set(np.flatnonzero(scores > threshold)).issubset(valid)
        ):
            raise ValueError("invalid tied selection or sentinel")
    return dict(
        batch=b,
        length=n,
        route=case.route,
        unique_valid_per_row=count,
        padding_per_row=2048 - count,
    )


def collect(lock, out, work, *, sampled_ties=False):
    locked = verified(lock)
    meta = dict(
        forecast_id=locked["id"],
        torch=torch.__version__,
        vllm=vllm.__version__,
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        native_sha=sha(
            __import__(bench.sparse_attn_indexer.__module__, fromlist=[""]).__file__
        ),
        fixture_sha=sha(bench.__file__),
        collector_sha=sha(__file__),
    )
    rows = []
    with bench.environment() as cfg:
        cases = [ties(cfg, b, n) for b in (1, 65) for n in (127, 2048, 2061)]
        if sampled_ties:
            cases.append(ties(cfg, 70, bench.CAPACITY))
        # Inspect the same short control before and after profiler use. All release
        # timings precede the first CUPTI capture in this process.
        control = bench.Case(cfg, 1, 1024, 712)

        def control_samples():
            with control.context():
                return {
                    s: samples(fn)
                    for s, fn in (
                        ("indexer", control.run),
                        ("scan", control.scan),
                        ("topk", control.topk),
                    )
                }

        before = control_samples()
        for i, r in enumerate(locked["rows"]):
            checkpoint = work / digest(meta) / f"timing-{i}.json"
            if checkpoint.exists():
                rows.append(verified(checkpoint)["row"])
                continue
            b, n = r["shape"]
            case = bench.Case(cfg, b, n, 91042 + i)
            with case.context():
                numerics = case.verify()
                timings = {
                    s: samples(fn)
                    for s, fn in (
                        ("indexer", case.run),
                        ("scan", case.scan),
                        ("topk", case.topk),
                    )
                }
            row = dict(
                shape=[b, n], route=case.route, samples_us=timings, numerics=numerics
            )
            rows.append(row)
            payload = dict(row=row)
            persist(checkpoint, dict(payload, id=digest(payload)))
        pre_trace = control_samples()
        for i, row in enumerate(rows):
            case = bench.Case(cfg, *row["shape"], 91042 + i)
            with case.context():
                row["graph"] = graph(case)
            print(i + 1, row["shape"], median(row["samples_us"]["indexer"]), flush=True)
        after = control_samples()
    doc = dict(
        **meta,
        rows=rows,
        tied_checks=cases,
        timing_control=dict(
            shape=[1, 1024], start=before, pre_trace=pre_trace, post_trace=after
        ),
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("lock", "out", "work"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--sampled-ties", action="store_true")
    a = ap.parse_args()
    collect(a.lock, a.out, a.work, sampled_ties=a.sampled_ties)
