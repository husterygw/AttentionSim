"""Effective SM issue interval for one-warp FP32 matrix tiles, no delta rule."""

import argparse
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, read_profile
from harness.native import persist


def collect():
    import torch
    import triton
    import triton.language as tl
    from harness.collect.graph_time import sample

    @triton.jit
    def project(X, A, Y, Slots):
        # Two independent normalized projection vectors, external rank-one
        # displacement. No gates, beta, residual, recurrent query or decay law.
        pid = tl.program_id(0)
        i, j = tl.arange(0, 32), tl.arange(0, 128)
        slot = tl.load(Slots + pid)
        p = X + slot * 4096 + i[:, None] * 128 + j[None, :]
        x = tl.load(p)
        a = tl.load(A + pid * 256 + j).to(tl.float32)
        c = tl.load(A + pid * 256 + 128 + j).to(tl.float32)
        a = a * tl.rsqrt(tl.sum(a * a, 0) + 1.0e-6)
        c = c * tl.rsqrt(tl.sum(c * c, 0) + 1.0e-6)
        r = tl.load(A + pid * 256 + i).to(tl.float32)
        x = x * a[None, :]
        y = tl.sum(x * c[None, :], 1)
        x += r[:, None] * c[None, :]
        z = tl.sum(x * a[None, :], 1)
        tl.store(Y + pid * 32 + i, y + z)
        tl.store(p, x)

    prop = torch.cuda.get_device_properties(0)
    if prop.name != "NVIDIA B200":
        raise ValueError("expected B200")
    torch.manual_seed(841)
    sm = prop.multi_processor_count
    n = sm * 24
    x = torch.randn(n * 4096, device="cuda")
    a = torch.randn(n * 256, dtype=torch.bfloat16, device="cuda")
    y = torch.empty(n * 32, device="cuda")
    ids = torch.arange(n, dtype=torch.int32, device="cuda")
    samples = {}
    for wave in (1, 2, 3):

        def run():
            return project[(wave * sm * 8,)](x, a, y, ids, num_warps=1)

        binary = run()
        samples[str(wave)] = sample(run)
    if binary.n_spills or not torch.isfinite(y).all():
        raise ValueError("invalid warp probe")
    return dict(uuid=str(prop.uuid), sm=sm, registers=binary.n_regs, samples_us=samples)


def freeze(raw):
    p = read_profile("recurrent_resource.json")
    times = {int(i): median(v) for i, v in raw["samples_us"].items()}
    step = (times[3] - times[1]) / 16
    if not times[1] < times[2] < times[3] or raw["sm"] != 148:
        raise ValueError("invalid resident warp sweep")
    data = dict(tile_id=p["id"], evidence=digest(raw), sm_issue_us=step)
    return dict(data, id=digest(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    raw = collect()
    persist(args.out, raw)
    persist(args.profile, freeze(raw))
