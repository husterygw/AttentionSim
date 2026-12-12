"""Measure cache residency and deferred writes on independent FP32 read-modify-write sweeps."""

import argparse
import csv
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.hardware.resource import load_resource
from harness.native import persist

EXTENTS = (16, 32, 48, 64, 72, 80, 88, 96, 104, 112, 120, 128, 160, 192, 256, 384)
MODES = ("hot", "cold")


def capture():
    import torch
    from microbench.recurrent_resource import _tile

    if torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("B200 required")
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    torch.manual_seed(112)
    x = torch.randn(max(EXTENTS) << 18, device="cuda")
    a = torch.rand(384, device="cuda") * 0.1 + 0.9
    ids = torch.arange(max(EXTENTS) * 64, device="cuda", dtype=torch.int32)
    sweep = torch.rand(l2 // 2, device="cuda")
    for mb in EXTENTS:

        def op():
            _tile[(mb * 64,)](x, a, x, ids, 32, "decay", 1, num_warps=1)

        op()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            op()
        for _ in range(6):
            graph.replay()
        for mode in MODES:
            if mode == "cold":
                sweep.sum()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            graph.replay()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()


def counters(path, keys):
    with path.open() as stream:
        reader = csv.DictReader(line for line in stream if line.startswith('"'))
        rows = [r for r in reader if r["ID"]]
    for key, row in zip(keys, rows, strict=True):
        if key["kernel"] not in row["Kernel Name"]:
            raise ValueError("unexpected Nsight Compute capture")
        yield dict(
            **key,
            read=int(row["dram__bytes_read.sum"]),
            write=int(row["dram__bytes_write.sum"]),
            l2=int(row["lts__t_bytes.sum"]),
        )


def freeze(rows):
    ref = read_profile("recurrent_resource.json")
    cap = load_resource()["inventory"]["l2_bytes"]
    cold = [r for r in rows if r["mode"] == "cold" and r["mb"] >= 160]
    hot = [r for r in rows if r["mode"] == "hot"]
    # Midpoint of the independent 50% read-miss transition bracket.
    first = next(i for i, r in enumerate(hot) if r["read"] > (r["mb"] << 19))
    limit = (hot[first - 1]["mb"] + hot[first]["mb"]) << 19
    deferred = median((r["mb"] << 20) - r["write"] for r in cold)
    if not 0 < deferred < cap or not 0 < limit <= cap:
        raise ValueError("invalid measured L2 transition")
    body = dict(
        tile_id=ref["id"], evidence=digest(rows), hot_fraction=limit / cap, deferred_fraction=deferred / cap
    )
    return dict(body, id=digest(body))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--profile", type=Path)
    args = cli.parse_args()
    if args.csv:
        keys = [dict(mb=mb, mode=m, kernel="_tile") for mb in EXTENTS for m in MODES]
        rows = list(counters(args.csv, keys))
        persist(args.out, rows)
        persist(args.profile, freeze(rows))
    else:
        capture()
