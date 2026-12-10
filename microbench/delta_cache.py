"""Paired rotating versus resident FP32 state with identical inputs and FLA kernel."""

import argparse
import json
from pathlib import Path
from math import ceil
import torch, vllm
from benchmarks.vllm.delta_core import DeltaCase
from harness.native import persist, sha

ROOT = Path(__file__).resolve().parents[1]


def collect(action):
    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("expected B200/vLLM 0.32")
    lock = ROOT / "reports/b200/delta/cache_frozen.json"
    if action == "measure":
        from harness.validation.delta_cache import freeze

        forecast = json.loads(lock.read_text())
        if forecast != freeze():
            raise ValueError("forecast changed")
        sizes = [(r["family"], r["b"], r["q"], r["heads"]) for r in forecast["cases"]]
    else:
        sizes = [
            (f, b, q, h)
            for f in ("kda", "gdn")
            for b, h in ((2, 16), (4, 24), (6, 48), (12, 48), (20, 48))
            for q in (1, 3)
        ]
    rows = []
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    for f, b, q, h in sizes:
        case = DeltaCase(f, b, q, h, "recurrent")
        ref = case.verify()
        ring = max(8, ceil(2 * l2 / (b * h * 128 * 128 * 4)))
        # Entry zero is reserved by FLA; each request uses one real slot.
        case.state = case.saved[1:].repeat((ring + 1, 1, 1, 1))
        indices = [(case.ids + i * b).contiguous() for i in range(ring)]
        graphs = {}
        for mode in ("hot", "rotating"):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for i in range(ring):
                    case.ids = indices[i if mode == "rotating" else 0]
                    case.run()
            g.replay()
            graphs[mode] = g
        samples = {k: [] for k in graphs}
        for rep in range(9):
            for mode in ("hot", "rotating") if rep % 2 == 0 else ("rotating", "hot"):
                graph = graphs[mode]
                # Re-establish the same initial cache regime before each event.
                graph.replay()
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                torch.cuda._sleep(2000000)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples[mode].append(start.elapsed_time(end) * 1000 / ring)
        rows.append(
            dict(
                family=f,
                b=b,
                q=q,
                heads=h,
                slots=ring,
                samples_us=samples,
                max_reference_error=ref,
            )
        )
        del graphs, case, indices, graph, g
    result = dict(
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
        l2_bytes=l2,
        rows=rows,
    )
    if action == "measure":
        result["lock_sha256"] = sha(lock)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("probe", "measure"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        persist(a.out, collect(a.action))
