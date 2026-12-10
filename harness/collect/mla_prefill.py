"""Measure archived geometries at the prepared vLLM core after locking forecasts."""

import argparse
from collections import Counter
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.mla_measure import launches
from harness.native import persist, sha
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill import REPORT, RAW, catalog


def collect(lock_path, out, work):
    import torch
    import vllm
    import flashinfer
    from vllm.vllm_flash_attn.cute import interface
    from benchmarks.flashinfer import mla_prefill as bench
    from benchmarks.flashinfer.mla import samples

    lock = verified(lock_path)
    props = torch.cuda.get_device_properties(0)
    env = dict(
        device=props.name,
        uuid=str(props.uuid),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        vllm=vllm.__version__,
        flashinfer=flashinfer.__version__,
        collector_sha256=sha(__file__),
        bench_sha256=sha(bench.__file__),
        fa4_sha256=sha(interface.__file__),
    )
    folder = work / digest(dict(lock=lock["id"], **env))
    rows = []
    with bench.environment() as cfg:
        routes = Counter()
        for (b, h, q), archive in catalog().items():
            backend, phase = bench.classify(cfg, b, h, q)
            selected = (
                backend
                if phase == "decode"
                else bench.get_mla_prefill_backend(cfg).get_name()
            )
            routes[f"{archive}/{selected}"] += 1
        for idx, pred in enumerate(lock["rows"]):
            s = pred["shape"]
            path = folder / f"{idx}.json"
            if path.exists():
                row = verified(path)["row"]
                if row["shape"] != s:
                    raise ValueError("checkpoint shape mismatch")
            else:
                torch.manual_seed(4781 + idx)
                run, check, selector = bench.operator(cfg, *s)
                check(run())
                kernels = launches(run)
                times = samples(run)
                row = dict(
                    shape=s,
                    selector=selector,
                    verified=True,
                    launches=kernels,
                    samples_us=times,
                )
                saved = dict(row=row)
                saved["id"] = digest(saved)
                persist(path, saved)
                del run, check
            rows.append(row)
            print(idx + 1, s, flush=True)
    doc = dict(
        forecast_id=lock["id"],
        boundary=lock["boundary"],
        catalog_default_routes=dict(routes),
        **env,
        rows=rows,
    )
    doc["id"] = digest(doc)
    persist(out, doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", type=Path, default=REPORT / "prefill_frozen.json")
    p.add_argument("--out", type=Path, default=RAW / "prefill_holdout.json")
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    collect(a.lock, a.out, a.work)
