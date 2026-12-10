"""Measure detached workers with the strides and fused operations of one V3.2 layer."""

import argparse
from pathlib import Path

import torch
import vllm
from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.vllm import dsa_module as bench
from harness.native import persist, sha

PROBES = ("input_proj", "fused_norm_rope", "q_absorb", "fused_q", "concat_q", "v_up")


def collect(out):
    rows = []
    with bench.runtime() as cfg:
        op = bench.layer(cfg)
        for b in (1, 2, 4, 8, 16, 32, 64, 96, 128):
            case = bench.Case(cfg, op, b, 2304, 8531 + b)
            with case.context():
                calls, _ = case.calls()
                rows.append(
                    dict(batch=b, samples_us={s: samples(calls[s]) for s in PROBES})
                )
    doc = dict(
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
        source=sha(__file__),
        fixture=sha(bench.__file__),
        rows=rows,
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    collect(ap.parse_args().out)
