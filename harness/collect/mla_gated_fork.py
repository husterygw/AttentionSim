"""Fresh K3 parallel/fused CUDA graphs for the isolated fork hypothesis."""

import argparse
from pathlib import Path

import torch

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer import mla_gated as bench
from benchmarks.flashinfer.mla import samples
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.mla_gated_fork import LOCK, RAW


def run(output=RAW / "gated_fork_confirmation.json"):
    lock = verified(LOCK)
    rows = []
    with bench.runtime() as cfg:
        layers = {}
        for i, c in enumerate(lock["rows"]):
            b, h, k = c["shape"]
            torch.manual_seed(93875 + i)
            if h not in layers:
                layers[h] = bench.layer(cfg, h)
            case = bench.Case(cfg, layers[h], b, k)
            with case.context():
                rows.append(
                    dict(
                        shape=c["shape"],
                        check=case.verify(),
                        samples_us=samples(case.run),
                    )
                )
    obj = dict(forecast_id=lock["id"], rows=rows, device=torch.cuda.get_device_name())
    persist(output, dict(obj, id=digest(obj)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RAW / "gated_fork_confirmation.json")
    run(parser.parse_args().output)
