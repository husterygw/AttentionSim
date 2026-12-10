"""Trace first-prompt MLA precision routes on diagnostic shapes."""

import torch
from benchmarks.flashinfer.mla_prefill_precision import (
    tensors,
    write_inputs,
    writer,
    operator,
    MODES,
)


def trace_routes(out):
    """Check selectors, dtypes and launch geometry on three non-holdout lengths."""
    from benchmarks.flashinfer.mla_prefill import environment
    from harness.collect.mla_measure import launches
    from harness.native import persist

    rows = []
    torch.manual_seed(1932)
    with environment() as cfg:
        for b, h, q in ((3, 4, 37), (2, 8, 641), (1, 2, 4993)):
            inputs = tensors(b * q, h)
            source = write_inputs(b, q)
            for mode in MODES:
                write, check_write = writer(b, q, mode != "bf16", source)
                check_write()
                ops, check, info = operator(cfg, (b, h, q), mode, inputs, write)
                rows.append(
                    dict(
                        shape=[b, h, q],
                        mode=mode,
                        **info,
                        numerics=check(),
                        launches=launches(ops["core"]),
                    )
                )
    persist(out, dict(rows=rows))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(
        description="Collect independent prefill precision dispatch traces"
    )
    p.add_argument("out", type=Path)
    trace_routes(p.parse_args().out)
