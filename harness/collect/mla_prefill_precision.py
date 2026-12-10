"""Measure three first-prompt modes on the same real GPU and input buffers."""

import argparse
from pathlib import Path
import torch
import flashinfer
import vllm
from benchmarks.flashinfer import mla_prefill_precision as bench
from benchmarks.flashinfer.mla_prefill import environment
from benchmarks.flashinfer.mla import samples
from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from harness.collect.mla_measure import launches
from harness.validation.mla_eval import verified


def collect(lock, out, work):
    lock = verified(lock)
    props = torch.cuda.get_device_properties(0)
    meta = dict(
        device=props.name,
        uuid=str(props.uuid),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        flashinfer=flashinfer.__version__,
        vllm=vllm.__version__,
        operator_sha256=sha(bench.__file__),
        collector_sha256=sha(__file__),
        forecast_id=lock["id"],
    )
    rows = []
    with environment() as cfg:
        for i, f in enumerate(lock["rows"]):
            shape = f["shape"]
            cp = work / digest(meta) / f"{i}.json"
            if cp.exists():
                row = verified(cp)["row"]
            else:
                torch.manual_seed(7310 + i)
                b, h, q = shape
                inputs = bench.tensors(b * q, h)
                source = bench.write_inputs(b, q)
                modes = {}
                order = bench.MODES[i % 3 :] + bench.MODES[: i % 3]
                for mode in order:
                    write, check_write = bench.writer(b, q, mode != "bf16", source)
                    check_write()
                    ops, check, info = bench.operator(cfg, shape, mode, inputs, write)
                    numerics = check()
                    trace = launches(ops["core"])
                    if not trace:
                        raise ValueError("missing core trace")
                    times = {k: samples(fn) for k, fn in ops.items()}
                    modes[mode] = dict(
                        **info, numerics=numerics, launches=trace, samples_us=times
                    )
                    del ops, check, write, check_write
                row = dict(shape=shape, modes=modes)
                doc = dict(row=row)
                persist(cp, dict(doc, id=digest(doc)))
                del inputs, source
            if row["shape"] != shape:
                raise ValueError("checkpoint mismatch")
            rows.append(row)
            print(i + 1, shape, flush=True)
    doc = dict(**meta, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("lock", "out", "work"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    collect(a.lock, a.out, a.work)
