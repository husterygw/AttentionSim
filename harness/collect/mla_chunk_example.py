"""Measure the predeclared diagnostic example, including isolated stages."""

import argparse
from pathlib import Path
from statistics import median
import torch

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla_prefill import shape_spec
from attention_sim.runtime import predict
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_chunk import Operator
from benchmarks.flashinfer.mla_prefill import environment
from harness.native import persist
from microbench.mla_chunk import operations


def collect():
    b, h, p, q = (1, 8, 8192, 512)
    spec = shape_spec(b, h, q)
    spec["requests"][0]["past_tokens"] = p
    pred = predict(spec)
    torch.manual_seed(1550)
    with environment() as cfg:
        op = Operator(cfg, (b, h, p, q))
        err = op.verify()
        hist = operations(op)
        kv = op.project(op.latent)[0].view(-1, h, 256)
        stages = dict(
            new_projection=lambda: op.project(op.latent),
            new_concat=lambda: op.impl._concat_k_nope_k_pe(kv[:, :, :128], op.rope),
            new_attention=op.suffix,
            history_gather=hist["gather"],
            history_projection=hist["projection"],
            history_concat=hist["concat"],
            history_attention=hist["history"],
            final_merge=hist["merge"],
            kv_update=op.update,
            core=op.core,
            forward_mha=op.forward,
            total=op.total,
        )
        times = {k: samples(fn) for k, fn in stages.items()}
    doc = dict(
        shape=[b, h, p, q],
        profile_id=pred["profile_id"],
        device=torch.cuda.get_device_name(),
        max_abs=err,
        samples_us=times,
        measured_us={k: median(v) for k, v in times.items()},
        predicted_us=dict(**pred["service_us"], **pred["boundary_us"]),
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    persist(ap.parse_args().out, collect())
