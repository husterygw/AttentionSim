"""Isolated Q preparation and current-slot writes; no attention invocation."""

import argparse
from pathlib import Path
import torch
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_fp8 import (
    operands,
    prepare,
    update,
    quantizer,
    QS,
    KS,
    FP8,
)
from benchmarks.flashinfer.mla_fp8 import environment
from harness.native import persist


def collect(path):
    torch.manual_seed(6031)
    rows = []
    with environment():
        op = quantizer()
        qs = torch.tensor(QS, device="cuda")
        ks = torch.tensor(KS, device="cuda")
        for b in (1, 5, 21, 85, 341, 1024):
            slots = torch.randperm(b, device="cuda") * 64 + 31
            latent = torch.randn(b, 512, device="cuda", dtype=torch.bfloat16)
            rope = torch.randn(b, 1, 64, device="cuda", dtype=torch.bfloat16)
            for fp8 in (False, True):
                dtype = "fp8" if fp8 else "bf16"
                cache = torch.zeros(
                    b, 64, 576, device="cuda", dtype=FP8 if fp8 else torch.bfloat16
                )
                fn = lambda: update(latent, rope, cache, slots, ks, fp8)
                rows.append(
                    dict(kind="kv_update", dtype=dtype, batch=b, samples_us=samples(fn))
                )
                for h in (1, 2, 4, 8, 16, 32, 64, 128):
                    parts = operands(b, h)
                    fn = lambda: prepare(parts, op, qs, fp8)
                    rows.append(
                        dict(
                            kind="q_prepare",
                            dtype=dtype,
                            batch=b,
                            heads=h,
                            samples_us=samples(fn),
                        )
                    )
            print("batch", b, flush=True)
    props = torch.cuda.get_device_properties(0)
    persist(path, dict(device=props.name, uuid=str(props.uuid), rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    collect(p.parse_args().out)
