"""Paired isolated costs for one rectangular-history diagnostic geometry."""

import argparse
from pathlib import Path
from statistics import median
import torch

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_chunk import Operator
from benchmarks.flashinfer.mla_prefill import environment
from harness.native import persist
from harness.validation.mla_chunk_precision import SCALES


def collect():
    shape = (1, 4, 8192, 512)
    rows = {}
    with environment() as cfg:
        for mode, scale in SCALES.items():
            torch.manual_seed(3396)
            op = Operator(cfg, shape, mode=mode, cache_scale=scale)
            op.verify()
            chunk = op.context.chunks[0]
            data = op.context.workspace[: chunk.num_context_tokens]

            def expand():
                return op.expand(data[:, :512], data[:, None, 512:], history=True)

            stages = dict(
                history_gather=lambda: op.gather(chunk),
                history_expand=expand,
                history_attention=lambda: op.history_attention(0),
                new_attention=op.suffix,
                core=op.core,
                forward_mha=op.forward,
                total=op.total,
            )
            times = {k: samples(fn) for k, fn in stages.items()}
            rows[mode] = dict(
                samples_us=times, measured_us={k: median(v) for k, v in times.items()}
            )
    doc = dict(
        shape=shape, modes=rows, device=torch.cuda.get_device_name(), cache_scale=SCALES
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    persist(ap.parse_args().out, collect())
