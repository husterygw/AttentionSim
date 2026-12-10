"""Measure isolated native V4.1 candidate-write and candidate-read kernels."""

import argparse
import json
from pathlib import Path
import torch, vllm
from benchmarks.vllm.v41_candidates import Case
from harness.collect.graph_time import sample
from harness.native import persist, sha

ROOT = Path(__file__).resolve().parents[1]


def collect(action):
    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("expected B200 vLLM 0.32")
    lock = ROOT / "reports/b200/v4/candidates_frozen.json"
    if action == "measure":
        from harness.validation.v41_candidates import freeze

        f = json.loads(lock.read_text())
        if f != freeze():
            raise ValueError("forecast changed")
        cases = f["cases"]
    else:
        cases = [
            dict(rows=r, width=w, kept=k, packed=p)
            for r in (1, 7, 39, 127)
            for w, k in ((255, 8), (1537, 16), (4095, 32), (16383, 32))
            for p in (False, True)
        ]
    rows = []
    for spec in cases:
        c = Case(*(spec[key] for key in ("rows", "width", "kept", "packed")))
        c.verify()
        rows.append(
            dict(
                rows=spec["rows"],
                width=spec["width"],
                kept=spec["kept"],
                packed=spec["packed"],
                full=sample(c.select),
                reindex=sample(c.mask),
            )
        )
    result = dict(
        rows=rows,
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
    )
    if action == "measure":
        result["lock_sha256"] = sha(lock)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("probe", "measure"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        persist(a.out, collect(a.action))
