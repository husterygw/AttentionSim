"""Independent rectangular FP8 ragged workers and detached prefill copy/write probes."""

import argparse
from pathlib import Path
from math import ceil
import torch
import flashinfer
from flashinfer.prefill import trtllm_ragged_attention_deepseek
from benchmarks.flashinfer.mla_prefill import environment
from benchmarks.flashinfer.mla_prefill_precision import (
    OPTS,
    FP8,
    writer,
    tensors,
    convert,
)
from benchmarks.flashinfer.mla import samples
from harness.native import persist
from harness.collect.mla_measure import launches


def rectangles():
    for q in (17, 71, 143, 241, 385, 897, 1793, 3585, 8065, 16257):
        layers = (
            (1, 8, 31, 74, 148, 296, 594, 1184)
            if q <= 241
            else (1, 5, 19, 73, 149, 297)
        )
        for groups in layers:
            h = next(h for h in (32, 16, 8, 4, 2, 1) if groups % h == 0)
            for extra in (9, 137, 649) if q <= 897 else (17, 513):
                if groups * (q + extra) <= 1400000:
                    yield groups // h, h, q, q + extra
    # Interleaved heads and multiple batches change KV reuse in the long mainloop.
    for h in (8, 32, 128):
        for b in (1, 3, 9):
            for q in (193, 737, 1985, 6081, 12033):
                if b * h * q <= 1700000:
                    yield b, h, q, q + 31


def worker(workspace, b, h, q, k):
    x = torch.randn(b * q, h, 192, **OPTS).to(FP8)
    key = torch.randn(b * k, h, 192, **OPTS).to(FP8)
    v = torch.randn(b * k, h, 128, **OPTS).to(FP8)
    cu = torch.arange(b + 1, dtype=torch.int32, device="cuda")
    cq, ck = cu * q, cu * k
    lens = torch.full((b,), k, dtype=torch.int32, device="cuda")

    def run():
        return trtllm_ragged_attention_deepseek(
            x,
            key,
            v,
            workspace,
            lens,
            q,
            k,
            192**-0.5,
            1.0,
            1.0,
            b,
            -1,
            cq,
            ck,
            enable_pdl=False,
            is_causal=True,
            return_lse=False,
            skip_all_rows_active_check=True,
        )

    out = run()
    # Last query sees the complete K sequence for bottom-right causal rectangles.
    prob = (key[-k:, -1].double() @ x[-1, -1].double() * 192**-0.5).softmax(0)
    ref = prob @ v[-k:, -1].double()
    if not torch.isfinite(out[-1, -1]).all():
        raise ValueError("nonfinite rectangular worker")
    return dict(
        shape=[b, h, q, k],
        max_abs=(out[-1, -1] - ref).abs().max().item(),
        samples_us=samples(run),
    )


def collect(out):
    torch.manual_seed(20191)
    with environment():
        ws = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
        rows = []
        for shape in rectangles():
            rows.append(worker(ws, *shape))
            if len(rows) % 40 == 0:
                print("rectangles", len(rows), flush=True)
        stages = []
        for n in (
            8,
            32,
            128,
            512,
            2048,
            8192,
            32768,
            65536,
            131072,
            262144,
            524288,
            1048576,
            2097152,
        ):
            h = min(n, 32)
            inputs = tensors(n // h, h)
            stages.append(
                dict(
                    kind="convert", size=n, samples_us=samples(lambda inputs=inputs: convert(inputs))
                )
            )
            del inputs
        for n in (16, 64, 256, 1024, 4096, 16384, 32768, 65536, 131072):
            for fp8 in (False, True):
                b = max(1, n // 256)
                run, check = writer(b, n // b, fp8)
                check()
                stages.append(
                    dict(
                        kind="write_fp8" if fp8 else "write_bf16",
                        size=n,
                        samples_us=samples(run),
                    )
                )
        props = torch.cuda.get_device_properties(0)
        persist(
            out,
            dict(
                device=props.name,
                sm=props.multi_processor_count,
                uuid=str(props.uuid),
                flashinfer=flashinfer.__version__,
                rectangles=rows,
                stages=stages,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    collect(p.parse_args().out)
