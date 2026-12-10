"""Verify, capture launch geometry, and time only the frozen MLA core boundary."""

import argparse
import json
import tempfile
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.native import persist, sha
from harness.validation.mla_eval import LOCK, RAW, verified


def launches(run):
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            run()
            torch.cuda.synchronize()
        trace = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    return [
        dict(name=e["name"], grid=e["args"].get("grid"), block=e["args"].get("block"))
        for e in events
        if e.get("cat") == "kernel"
    ]


def run_holdout(lock_path, out, work):
    import torch
    import flashinfer
    import vllm
    from benchmarks.flashinfer import mla

    lock = verified(lock_path)
    device = torch.cuda.get_device_properties(0)
    if "B200" not in device.name:
        raise ValueError("requires local B200")
    provenance = dict(
        uuid=str(device.uuid),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        flashinfer=flashinfer.__version__,
        vllm=vllm.__version__,
        operator_sha256=sha(mla.__file__),
        collector_sha256=sha(__file__),
    )
    folder = Path(work) / digest(dict(lock=lock["id"], **provenance))
    rows = []
    for i, r in enumerate(lock["rows"]):
        torch.manual_seed(7240 + i)
        shape = r["shape"]
        checkpoint = folder / f"{i}.json"
        if checkpoint.exists():
            row = verified(checkpoint)["observation"]
            if row["shape"] != shape:
                raise ValueError("checkpoint shape mismatch")
            rows.append(row)
            continue
        run, check, selector = mla.operator(*shape)
        check(run())
        kernels = launches(run)
        times = mla.samples(run)
        names = " ".join(k["name"].lower() for k in kernels)
        dispatch = "trtllm-gen" if "fmhasm100" in names else "unresolved"
        rows.append(
            dict(
                shape=shape,
                verified=True,
                selector=selector,
                dispatch=dispatch,
                launches=kernels,
                samples_us=times,
            )
        )
        saved = dict(observation=rows[-1])
        saved["id"] = digest(saved)
        persist(checkpoint, saved)
        print(i + 1, shape, dispatch, flush=True)
        del run, check
    doc = dict(
        forecast_id=lock["id"],
        boundary=lock["boundary"],
        device=device.name,
        **provenance,
        entry="FlashInferMLAImpl.forward_mqa; explicit FLASHINFER_MLA backend",
        rows=rows,
    )
    doc["id"] = digest(doc)
    persist(out, doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", type=Path, default=LOCK)
    p.add_argument("--out", type=Path, default=RAW)
    p.add_argument("--work", type=Path, default=Path("outputs/mla-checkpoints"))
    a = p.parse_args()
    run_holdout(a.lock, a.out, a.work)
