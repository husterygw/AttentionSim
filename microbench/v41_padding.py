"""V4.1 FULL decode. Hold the selected pages fixed while changing issued CTA count."""

import argparse
from dataclasses import replace
from pathlib import Path

from attention_sim.hardware.loader import digest, read_profile
from harness.native import persist
from microbench.v41_decode_resource import cluster, launches, model, spec

BUCKETS = (1, 2, 4, 8, 16, 24, 32)


def points(counters):
    if counters:
        for ratio in (0, 1, 2):
            for b, m in ((3, 3), (3, 4), (4, 4), (5, 8), (8, 8)):
                yield ratio, b, m, 1326, False
        return
    for ratio in (0, 1, 2):
        for past in (42, 193) if not ratio else (193, 1326):
            for m in BUCKETS:
                prev = BUCKETS[BUCKETS.index(m) - 1] if m > 1 else 0
                for b in sorted({prev + 1, max(1, m - 1), m}):
                    for issued in sorted({b, m}):
                        yield ratio, b, issued, past, False
            if past == 1326:
                for b in (3, 4, 5, 8, 9, 16):
                    yield ratio, b, next(n for n in BUCKETS if n >= b), past, True


def collect(counters):
    import torch
    import vllm

    from benchmarks.vllm.v41_decode_resource import Case
    from microbench.v4_csa_indexer_resource import eviction

    p = read_profile(model.PROFILE)
    device = torch.cuda.get_device_properties(0)
    if device.name != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires a local vLLM 0.32.0 B200")
    evict = eviction().sum
    rows = []
    for ratio, b, m, past, local in points(counters):
        d = model.shape(spec(ratio, [past] * b), BUCKETS)
        d = replace(cluster(d) if local else d, graph_batch=m)
        layout = p["layouts"][str(ratio)]
        fixture = Case(d, layout)
        numeric = fixture.verify()
        if counters:
            evict()
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range("v41_padding"):
                fixture.run()
                torch.cuda.synchronize()
            continue
        row = {"ratio": ratio, "b": b, "m": m, "past": past, "clustered": local, "numeric": numeric}
        for state in ("hot", "cold"):
            taps = launches(fixture, state, evict)
            row[state] = {k: v["samples_us"] for k, v in taps.items()}
        rows.append(row)
        print(len(rows), ratio, b, m, past, local, flush=True)
    return {
        "profile_id": p["id"],
        "device": device.name,
        "uuid": str(device.uuid),
        "vllm": vllm.__version__,
        "rows": rows,
    }


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--counters", action="store_true")
    args = parser.parse_args()
    if not args.counters and not args.out:
        parser.error("an output file is required for timing")
    with torch.inference_mode():
        record = collect(args.counters)
        if not args.counters:
            persist(args.out, dict(record, id=digest(record)))
