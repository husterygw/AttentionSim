"""AB16/17: measure only the two individual services, never their combined forward."""

import argparse
from pathlib import Path
import torch
import vllm
from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.vllm.dsa_indexer import Case, environment
from harness.native import persist

BATCHES = (1, 2, 4, 8, 16, 32, 48, 64, 65, 96, 128)
LENGTHS = (
    1,
    63,
    255,
    1023,
    2047,
    2049,
    4095,
    4097,
    8191,
    8193,
    16383,
    16385,
    32767,
    32769,
    49151,
    65535,
)


def collect(out):
    rows = []
    with environment() as cfg:
        for b in BATCHES:
            for length in LENGTHS:
                case = Case(cfg, b, length, 1300 + b + length)
                scan = samples(case.scan)
                topk = samples(case.topk)
                rows.append(
                    dict(
                        batch=b,
                        length=length,
                        topk_backend=case.route,
                        scan_us=scan,
                        topk_us=topk,
                    )
                )
            print("completed", b, flush=True)
    doc = dict(
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
        rows=rows,
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    collect(parser.parse_args().out)
