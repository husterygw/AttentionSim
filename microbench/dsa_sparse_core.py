"""AB18 calibration: independent mapping, checksum gather and fixed fused kernels."""

import argparse
from pathlib import Path
import torch
import vllm
from benchmarks.flashinfer.mla import samples
from benchmarks.vllm.dsa_sparse_core import Case, runtime
from attention_sim.hardware.loader import digest
from attention_sim.paths.dsa_sparse_core import geometry, HEADS
from harness.suites.dsa_sparse_core import access, problem
from harness.native import persist


def probes(k):
    yield k, "recent", "sorted", "linear"
    if k == 1:
        return
    n = min(65536, k * 16)
    for pattern, order, layout in [
        ("recent", "sorted", "permuted"),
        ("recent", "shuffled", "permuted"),
        ("cluster", "sorted", "linear"),
        ("cluster", "sorted", "permuted"),
        ("random", "sorted", "linear"),
        ("random", "sorted", "permuted"),
        ("random", "shuffled", "permuted"),
    ]:
        yield n, pattern, order, layout
    if k == 2048:
        for n in (4096, 8192, 65536):
            for pattern in ("cluster", "random"):
                for order in ("sorted", "shuffled"):
                    yield n, pattern, order, "permuted"


def collect(out, work, capacity=False):
    from harness.validation.mla_eval import verified
    from harness.native import sha

    import inspect

    rows = []
    meta = dict(
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
        source=sha(__file__),
        fixture_sha=sha(inspect.getfile(Case)),
    )
    with runtime() as cfg:
        for b in (32, 48, 64, 96, 128) if capacity else (1, 2, 4, 8, 16, 32):
            for h in HEADS:
                checkpoint = (
                    work
                    / ("capacity" if capacity else "base")
                    / digest(meta)
                    / f"{b}-{h}.json"
                )
                if checkpoint.exists():
                    rows.extend(verified(checkpoint)["rows"])
                    continue
                group = []
                for k in (2048,) if capacity else (1, 64, 256, 1024, 2048):
                    for n, pattern, order, layout in probes(k):
                        if capacity and n > 32768:
                            continue
                        seed = 1721 + b * 3 + k
                        table, ids = access(b, n, k, pattern, order, layout, seed)
                        case = Case(cfg, h, table, ids, seed)
                        times = {"fused": samples(case.fused)}
                        if h == 16:
                            times.update(
                                gather=samples(case.gather),
                                mapping=samples(case.convert),
                            )
                        group.append(
                            dict(
                                b=b,
                                h=h,
                                k=k,
                                n=n,
                                pattern=pattern,
                                order=order,
                                layout=layout,
                                seed=seed,
                                features=geometry(problem(h, n, table, ids))[-1],
                                backend=case.backend,
                                samples_us=times,
                            )
                        )
                        del case
                payload = dict(rows=group)
                persist(checkpoint, dict(payload, id=digest(payload)))
                rows.extend(group)
                print(b, h, len(group), flush=True)
    doc = dict(**meta, rows=rows)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ("out", "work"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--capacity", action="store_true")
    a = ap.parse_args()
    collect(a.out, a.work, a.capacity)
