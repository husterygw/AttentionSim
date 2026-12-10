"""Change physical KV sharing while holding useful values, indices and tile work fixed."""

import argparse
from pathlib import Path
import torch
from harness.native import persist, sha
from microbench.dsa_pipeline import Worker, sample


def probe(binary):
    if torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("expected B200")
    rows = []
    for n in (29, 57, 93, 137):
        w = Worker(binary, n, False)
        local = torch.arange(2048, device="cuda")[None, :].expand(n, -1)
        for k in (384, 768, 1408, 1920):
            for private in (False, True):
                # Match the native comparison's physically contiguous per-query rows.
                w.base.copy_(
                    local
                    + torch.arange(n, device="cuda")[:, None] * (k if private else 0)
                )
                w.set_length(k)
                stages = {
                    mode: sample(w, mode, k, None, False, "")
                    for mode in ("gather", "overlap")
                }
                rows.append(dict(rows=n, k=k, private=private, stages=stages))
    return dict(
        rows=rows,
        binary=sha(binary),
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        persist(a.out, probe(a.binary))
