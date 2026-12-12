"""Collect independent cache diagnostics with ncu --profile-from-start off."""

import argparse
from pathlib import Path

from harness.native import persist
from microbench.recurrent_cache import counters
from microbench.recurrent_native import fixture


def main():
    import torch
    import vllm

    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("B200 vLLM 0.32.0 required")
    sweep = torch.ones(torch.cuda.get_device_properties(0).L2_cache_size // 2, device="cuda")
    for family, heads in (("kda", 96), ("gdn", 32)):
        for batch in (1, 8, 16, 32, 64):
            case, run = fixture(family, batch, heads)
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            for _ in range(6):
                graph.replay()
            for mode in ("hot", "cold"):
                if mode == "cold":
                    sweep.sum()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                graph.replay()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.csv:
        keys = [
            dict(family=f, batch=b, mode=m, kernel=k)
            for f, k in (
                ("kda", "kda_decode_fusion_many_heads_kernel"),
                ("gdn", "fused_recurrent_gated_delta_rule_packed_decode_kernel"),
            )
            for b in (1, 8, 16, 32, 64)
            for m in ("hot", "cold")
        ]
        persist(args.out, list(counters(args.csv, keys)))
    else:
        main()
