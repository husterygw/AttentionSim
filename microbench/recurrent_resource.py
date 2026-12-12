"""RM19 independent FP32 tile probes. No vLLM operator or production inputs."""
import argparse
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from attention_sim.hardware.loader import digest
from attention_sim.hardware.resource import load_resource
from harness.collect.graph_time import sample
from harness.native import persist, sha


@triton.jit
def _tile(X, A, Y, Slots, R: tl.constexpr, KIND: tl.constexpr, REPS: tl.constexpr):
    # Two independent projection reductions and an externally supplied outer
    # product. Neither reduction feeds the update. There is no delta rule here.
    pid = tl.program_id(0)
    i, j = tl.arange(0, R), tl.arange(0, 128)
    p = X + tl.load(Slots + pid) * R * 128 + i[:, None] * 128 + j[None, :]
    x = tl.load(p)
    a = tl.load(A + j)
    c = tl.load(A + 128 + j)
    r = tl.load(A + 256 + i)
    z = tl.full((R,), 0., tl.float32)
    for _ in tl.static_range(REPS):
        if KIND == 'decay' or KIND == 'mix':
            x *= a[None, :]
        if KIND == 'dot' or KIND == 'mix':
            z += tl.sum(x * c[None, :], 1)
        if KIND == 'outer' or KIND == 'mix':
            x += r[:, None] * c[None, :]
        if KIND == 'mix':
            z += tl.sum(x * a[None, :], 1)
    tl.store(p, x)
    if KIND == 'dot' or KIND == 'mix':
        tl.store(Y + pid * R + i, z)


@triton.jit
def _vector(X, Y, CONV: tl.constexpr):
    p = tl.program_id(0) * 128 + tl.arange(0, 128)
    x = tl.load(X + p)
    if CONV:
        for t in tl.static_range(1, 4):
            x += tl.load(X + p + t * 128) * 0.25
        x *= tl.sigmoid(x)
    y = x * tl.rsqrt(tl.sum(x * x, 0) + 1.e-6)
    tl.store(Y + p, y * tl.sigmoid(tl.exp(x)))


def collect():
    gpu = torch.cuda.get_device_properties(0)
    resource = load_resource()
    sm = gpu.multi_processor_count
    if gpu.name != 'NVIDIA B200' or sm != resource['inventory']['sm_count']:
        raise ValueError('expected B200')
    torch.manual_seed(20261212)
    a = torch.rand(384, device='cuda') * .1
    a[:128].add_(.9)
    x = torch.rand((sm * 32 * 128 * 128,), device='cuda')
    y = torch.empty_like(x)
    slots = torch.arange(sm * 32, dtype=torch.int32, device='cuda')
    sweep = torch.ones(gpu.L2_cache_size // 2, device='cuda')
    probes = {}

    def probe(name, fn):
        fn()
        values = sample(fn)
        probes[name] = values
        print(name, round(median(values), 4), flush=True)
        return median(values)

    for conv in (True, False):
        probe('vector_conv' if conv else 'vector_gate',
              lambda: _vector[(sm,)](x, y, conv, num_warps=1))
    for rows, warps in ((128, 8), (32, 1)):
        for n, label in ((sm // 4, 'fill'), (sm * 8 * (128 // rows), 'full')):
            for kind in ('decay', 'dot', 'outer', 'mix'):
                for rep in ((1, 5) if kind == 'mix' else (1,)):
                    probe(f'{rows}_{label}_{kind}_{rep}',
                          lambda: _tile[(n,)](x, a, y, slots, rows, kind, rep, num_warps=warps))
        # Capture a dependent cold slot lookup and state fetch. The cache
        # sweep precedes the probe in the graph and is outside its duration.
        from harness.collect.mla_worker_decode import kernel_timings
        for mode, prepare in [('resident', None), ('evicted', sweep.sum)]:
            stage = kernel_timings(
                lambda: _tile[(sm // 4,)](x, a, y, slots, rows, 'mix', 1, num_warps=warps),
                prepare, launch_details=True)[-1]
            probes[f'{rows}_{mode}'] = stage['samples_us']
    if not torch.isfinite(x).all():
        raise ValueError('probe overflow')
    return dict(device=gpu.name, uuid=str(gpu.uuid), torch=torch.__version__,
                triton=triton.__version__, resource_id=resource['id'],
                source_sha256=sha(__file__), samples_us=probes)


def freeze(data):
    resource = load_resource()
    if (data['resource_id'] != resource['id'] or data['source_sha256'] != sha(__file__)
            or data['device'] != 'NVIDIA B200'):
        raise ValueError('incompatible RM19 microbench')
    profile = dict(kind='rm19_tile', resource_id=resource['id'], evidence=digest(data), tiles={})
    samples = data['samples_us']
    for rows in (32, 128):
        def time(size, rep):
            return median(samples[f'{rows}_{size}_mix_{rep}'])
        # Extra iterations reuse register state, so the marginal service
        # excludes global loads, final writeback and graph submission.
        per_sm = (time('full', 5) - time('full', 1)) / (4 * 8 * (128 // rows))
        if per_sm <= 0:
            raise ValueError('nonpositive tile service')
        profile['tiles'][str(rows)] = dict(fill_us=time('fill', 1), sm_tile_us=per_sm)
    # One shared incremental memory latency for indirect addressing.
    profile['miss_us'] = median(median(samples[f'{r}_evicted']) - median(samples[f'{r}_resident'])
                                for r in (32, 128))
    return dict(profile, id=digest(profile))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('raw', type=Path)
    cli.add_argument('profile', type=Path)
    args = cli.parse_args()
    data = collect()
    persist(args.raw, data)
    persist(args.profile, freeze(data))
