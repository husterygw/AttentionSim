"""Isolate the native gather, FP8 prefill logits, and row-wise Top-K workers."""

import argparse
from pathlib import Path

import torch
import vllm

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.vllm.dsa_prefill_indexer import Case, Runner, eager_samples, module
from harness.native import persist, sha


def collect(out):
    rows = []
    with module.runtime() as cfg:
        runner = Runner(cfg)
        for b in (1, 2, 4, 8, 16, 32, 64, 128):
            cap = 8192 // b
            lengths = sorted(
                {
                    v
                    for v in (
                        2,
                        12,
                        24,
                        48,
                        80,
                        112,
                        160,
                        224,
                        320,
                        448,
                        640,
                        896,
                        1152,
                        1408,
                        1792,
                        1984,
                        2112,
                        2560,
                        3328,
                        3968,
                        4352,
                        5376,
                        6656,
                        7680,
                        cap - max(1, cap // 32),
                    )
                    if v <= cap
                }
            )
            for n in lengths:
                c = Case(runner, b, n, 7318 + b + n)
                with c.context("full"):
                    c.prepared()
                    calls = c.stages()
                    assert [s for s, _ in calls] == ["gather", "scan", "topk"]
                    times = {s: samples(fn) for s, fn in calls}
                    gather, scan, select = (fn for _, fn in calls)

                    def linked(gather=gather, scan=scan, select=select):
                        gather()
                        logits = scan()
                        select.func(logits, *select.args[1:], **select.keywords)

                    # Prepared native operands, without the high-level indexer wrapper.
                    compound = {"full": samples(linked), "eager": eager_samples(linked)}
                    rows.append(
                        {
                            "batch": b,
                            "length": n,
                            "samples_us": times,
                            "linked_us": compound,
                        }
                    )
                del c, calls
            print(b, "calibrated", flush=True)
    d = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "source": sha(__file__),
        "rows": rows,
    }
    persist(out, dict(d, id=digest(d)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    collect(ap.parse_args().out)
