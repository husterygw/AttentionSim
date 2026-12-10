import json
from pathlib import Path
from statistics import median
import torch
from attention_sim.problem import Problem, from_shape
from benchmarks.paged import prepare, verify
from harness.native import persist, sha


def time_graph(fn):
    fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(30):
            fn()
    for _ in range(5):
        g.replay()
    samples = []
    for _ in range(7):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000 / 30)
    return samples


def run(suite, out):
    import triton

    torch.manual_seed(6701)
    cfg = json.loads(Path(suite).read_text())
    train = []
    for c in cfg["train_ctas"]:
        for tokens in cfg["train_tokens"]:
            spec = from_shape([1, c, 1, 1, tokens - 1])
            spec["layout"] = "paged"
            p = Problem.parse(spec)
            for mode, name in [(1, "score"), (2, "normalize_value")]:
                _, part, merge, _ = prepare(p, mode)
                train.append(
                    dict(ctas=c, tokens=tokens, probe=name, samples_us=time_graph(part))
                )
            for s in (1, 2, 4):
                split = Problem.parse(dict(spec, split_kv=s))
                _, part, merge, _ = prepare(split, 2)
                part()
                train.append(
                    dict(
                        ctas=c,
                        tokens=tokens,
                        splits=s,
                        probe="merge",
                        samples_us=time_graph(merge),
                    )
                )
    tests = []
    for spec in cfg["holdout"]:
        p = Problem.parse(spec)
        call, _, _, tensors = prepare(p)
        verify(p, call, tensors)
        times = time_graph(call)
        tests.append(
            dict(problem=spec, verified=True, us=median(times), samples_us=times)
        )
    meta = dict(
        suite_sha256=sha(suite),
        device=str(torch.cuda.get_device_properties(0)),
        triton=triton.__version__,
    )
    persist(Path(out) / "paged_primitives.json", dict(meta, rows=train))
    persist(Path(out) / "paged_holdout.json", dict(meta, rows=tests))


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
