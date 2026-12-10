"""Paired CUDA Graph observations on the shapes and boundaries in a frozen forecast."""

import argparse
from pathlib import Path
from statistics import median
import torch
import flashinfer
import vllm
from benchmarks.flashinfer import mla_fp8 as bench
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_fp8 import environment
from harness.collect.mla_measure import launches
from harness.native import persist, sha
from harness.validation.mla_eval import verified
from attention_sim.hardware.loader import digest


def observe(shape, quant, trace_prepare=False, fp8_first=False):
    operators = bench.paired(*shape, quant)
    observation = {}
    pairs = list(zip(("bf16", "fp8"), operators, strict=True))
    for dtype, (fns, verify) in reversed(pairs) if fp8_first else pairs:
        numerics = verify()
        trace = launches(fns["core"])
        if not any(
            ("QkvE4m3" if dtype == "fp8" else "QkvBfloat16") in r["name"] for r in trace
        ):
            raise ValueError(f"unexpected {dtype} launch: {trace}")
        row = dict(
            **numerics,
            launches=trace,
            samples_us={key: samples(fn) for key, fn in fns.items()},
        )
        if trace_prepare:
            row["q_prepare_launches"] = launches(fns["q_prepare"])
            row["kv_update_launches"] = launches(fns["kv_update"])
        observation[dtype] = row
    return dict(shape=shape, **observation)


def collect(lock_path, out, work):
    lock = verified(lock_path)
    props = torch.cuda.get_device_properties(0)
    provenance = dict(
        device=props.name,
        sm=props.multi_processor_count,
        uuid=str(props.uuid),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        vllm=vllm.__version__,
        flashinfer=flashinfer.__version__,
        operator_sha256=sha(bench.__file__),
        collector_sha256=sha(__file__),
        forecast_id=lock["id"],
    )
    rows = []
    with environment():
        quant = bench.quantizer()
        for i, r in enumerate(lock["rows"]):
            cp = work / digest(provenance) / f"{i}.json"
            if cp.is_file():
                row = verified(cp)["row"]
            else:
                torch.manual_seed(9510 + i)
                row = observe(r["shape"], quant, i == 0, fp8_first=bool(i % 2))
                obj = dict(row=row)
                persist(cp, dict(obj, id=digest(obj)))
            if row["shape"] != r["shape"]:
                raise ValueError("checkpoint geometry mismatch")
            rows.append(row)
            print(
                i + 1,
                row["shape"],
                round(median(row["fp8"]["samples_us"]["core"]), 3),
                flush=True,
            )
    doc = dict(**provenance, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    collect(a.lock, a.out, a.work)
