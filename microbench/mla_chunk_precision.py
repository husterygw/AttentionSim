"""Isolated stage timings for quantized MLA history prefill."""

import argparse
from pathlib import Path

import torch
import vllm
from vllm.v1.attention.backends.utils import log2_lse_to_ln

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer import mla_chunk
from benchmarks.flashinfer.mla_fp8 import FP8
from benchmarks.flashinfer.mla_prefill import environment
from harness.native import persist, sha
from harness.validation.mla_eval import verified
from microbench.mla_chunk import primitive_shapes


def stages(op):
    chunk = op.context.chunks[0]
    if not op.low:
        return {"dequant_gather": lambda: op.gather(chunk)}
    n = chunk.num_context_tokens
    h = op.shape[1]
    data = op.context.workspace[:n]
    latent = data[:, :512]
    kv = op.project(latent.to(torch.bfloat16))[0].view(n, h, 256)
    encoded = kv.to(FP8)
    _, lse = op.suffix()
    return dict(
        raw_gather=lambda: op.gather(chunk),
        latent_cast=lambda: latent.to(torch.bfloat16),
        kv_cast=lambda: kv.to(FP8),
        fp8_concat=lambda: op.impl._concat_k_nope_k_pe(
            encoded[:, :, :128], data[:, None, 512:]
        ),
        history=lambda: op.history_attention(0),
        suffix_lse=lambda: log2_lse_to_ln(lse),
    )


def run(out, work):
    suite = verified("configs/suites/mla/chunk.json")
    holdout = {tuple(r["shape"]) for r in suite["rows"]}
    meta = dict(
        suite_id=suite["id"],
        torch=torch.__version__,
        vllm=vllm.__version__,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        device=torch.cuda.get_device_name(),
        source_sha=sha(__file__),
        operator_sha=sha(mla_chunk.__file__),
    )
    rows = []
    with environment() as cfg:
        for i, shape in enumerate(primitive_shapes()):
            if shape in holdout:
                raise ValueError("holdout overlap")
            row = dict(
                shape=list(shape),
                partition="validation" if i % 5 == 0 else "calibration",
                samples_us={},
            )
            for mode in ("fp8_cache", "fp8_compute"):
                cp = work / digest(meta) / f"{i}-{mode}.json"
                if cp.is_file():
                    result = verified(cp)["times"]
                else:
                    torch.manual_seed(2557 + i)
                    op = mla_chunk.Operator(
                        cfg,
                        shape,
                        mode=mode,
                        cache_scale=0.25 if mode == "fp8_cache" else 1.0,
                    )
                    if len(op.history) != 1:
                        raise ValueError("expected single segment")
                    result = {k: samples(fn) for k, fn in stages(op).items()}
                    del op
                    persist(cp, dict(times=result, id=digest(dict(times=result))))
                row["samples_us"].update(result)
            rows.append(row)
            print(i + 1, shape, flush=True)
    doc = dict(**meta, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("work", type=Path)
    args = ap.parse_args()
    run(args.out, args.work)
