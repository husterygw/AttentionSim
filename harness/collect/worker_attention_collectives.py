"""Measure DCP/PCP NCCL operations separately, on two local B200 ranks."""

import argparse
import os
from pathlib import Path

from harness.native import persist


def main():
    import torch
    import torch.distributed as dist

    from harness.collect.mla_worker_decode import kernel_timings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--delay-probe", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    if (
        torch.cuda.get_device_name() != "NVIDIA B200"
        or int(os.environ["WORLD_SIZE"]) != 2
    ):
        parser.error("run torchrun on two NVLink-connected B200 ranks")
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    rows = []
    try:
        for op, types in (
            ("gather", (torch.bfloat16, torch.float32)),
            ("scatter", (torch.bfloat16,)),
        ):
            for dtype in types:
                sizes = (512, 8192, 131072) if args.delay_probe else (
                    16,
                    32,
                    64,
                    128,
                    256,
                    512,
                    1024,
                    2048,
                    4096,
                    8192,
                    16384,
                    32768,
                    65536,
                    131072,
                    262144,
                    524288,
                    1048576,
                )
                for n in sizes:
                    shard = torch.ones(n, dtype=dtype, device="cuda")
                    whole = torch.ones(2 * n, dtype=dtype, device="cuda")
                    if op == "gather":

                        def launch():
                            dist.all_gather_into_tensor(whole, shard)
                    else:

                        def launch():
                            dist.reduce_scatter_tensor(shard, whole)

                    delays = (0, 32_000, 128_000) if args.delay_probe else (0,)
                    for cycles in delays:
                        delayed_ranks = (0, 1) if cycles else (None,)
                        for delayed in delayed_ranks:
                            def step():
                                if rank == delayed:
                                    torch.cuda._sleep(cycles)
                                launch()

                            dist.barrier()
                            timings = kernel_timings(step, launch_details=True)
                            measured = [v for v in timings if "ncclDevKernel_" in v["kernel"]]
                            if len(measured) != 1:
                                raise ValueError("expected one NCCL collective")
                            row = dict(
                                operation=op,
                                dtype=str(dtype),
                                bytes_per_rank=n * shard.element_size(),
                                timing=measured[0],
                            )
                            if args.delay_probe:
                                delay = [v for v in timings if "spin_kernel" in v["kernel"]]
                                if len(delay) != int(rank == delayed):
                                    raise ValueError("unexpected injected GPU delay kernel count")
                                row.update(
                                    delay_cycles=cycles,
                                    delayed_rank=delayed,
                                    delay_us=sum(v["us"] for v in delay),
                                )
                            rows.append(row)
        persist(args.output / f"rank{rank}.json", rows)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
