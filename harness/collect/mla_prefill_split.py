"""Measure locked default vLLM split prompts, with graph timing and stage traces."""

import argparse
from pathlib import Path

import torch
import vllm
from vllm.vllm_flash_attn.cute import interface
from benchmarks.flashinfer import mla_prefill, mla_split
from benchmarks.flashinfer.mla import samples
from attention_sim.hardware.loader import digest
from harness.native import sha, persist
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill_split import LOCK, OBS


def collect(lock_path, out):
    lock = verified(lock_path)
    rows = []
    with mla_prefill.environment() as cfg:
        for i, p in enumerate(lock["rows"]):
            torch.manual_seed(5431 + i)
            run, check, backend = mla_prefill.operator(cfg, *p["shape"])
            output, meta = mla_split.capture(run)
            check(output)
            reserved, active = meta["reserved"], meta["active"]
            del output, meta
            stages = mla_split.trace(run)
            times = samples(run)
            rows.append(
                dict(
                    shape=p["shape"],
                    reserved=reserved,
                    active=active,
                    verified=True,
                    backend=backend,
                    stages=stages,
                    samples_us=times,
                )
            )
            del run, check
            print(p["group"], p["shape"], flush=True)
    device = torch.cuda.get_device_properties(0)
    doc = dict(
        forecast_id=lock["id"],
        boundary=lock["boundary"],
        rows=rows,
        device=device.name,
        uuid=str(device.uuid),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        vllm=vllm.__version__,
        fa4_sha256=sha(interface.__file__),
        collector_sha256=sha(__file__),
        trace_sha256=sha(mla_split.__file__),
        bench_sha256=sha(mla_prefill.__file__),
    )
    doc["id"] = digest(doc)
    persist(out, doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--out", type=Path, default=OBS)
    args = parser.parse_args()
    collect(args.lock, args.out)
