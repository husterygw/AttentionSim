"""Independent rectangular FA4 workers and standalone FP32 split reduction on B200."""

import argparse
from pathlib import Path

import torch
from benchmarks.flashinfer.mla import samples
from harness.native import persist, sha


def worker(n, rows, keys, tile_n, shared=False):
    # Exactly one Q work tile per head. Non-square Q/K offsets vary the visible
    # depth without running vLLM or a complete square causal prompt.
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(rows, n, 192, **opts)
    count = 1 if shared else n
    k = torch.randn(keys, count, 192, **opts).expand(keys, n, 192)
    v = torch.randn(keys, count, 256, **opts)[..., 128:].expand(keys, n, 128)
    sq = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    sk = torch.tensor([0, keys], dtype=torch.int32, device="cuda")
    out = torch.empty(rows, n, 128, **opts)

    def run():
        return _flash_attn_fwd(
            q,
            k,
            v,
            cu_seqlens_q=sq,
            cu_seqlens_k=sk,
            max_seqlen_q=rows,
            max_seqlen_k=keys,
            softmax_scale=192**-0.5,
            causal=True,
            tile_mn=(128, tile_n),
            num_splits=1,
            out=out,
        )[0]

    run()
    for t in (0, rows - 1):
        valid = keys - rows + t + 1
        if valid < 1:
            continue
        p = (k[:valid, -1].double() @ q[t, -1].double() * 192**-0.5).softmax(0)
        torch.testing.assert_close(
            out[t, -1].double(), p @ v[:valid, -1].double(), atol=0.009, rtol=0.025
        )
    return dict(
        kind="worker",
        workers=n,
        q=rows,
        k=keys,
        tile_n=tile_n,
        shared=shared,
        samples_us=samples(run),
    )


def combine(rows, splits):
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd_combine

    x = torch.randn(splits, rows, 1, 128, device="cuda")
    lse = torch.randn(splits, 1, rows, device="cuda").transpose(1, 2)
    z = torch.empty(rows, 1, 128, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, rows], device="cuda", dtype=torch.int32)

    def run():
        _flash_attn_fwd_combine(x, lse, z, cu_seqlens=cu)

    run()
    ref = (x[:, 0, 0].double() * lse[:, 0, 0].double().softmax(0)[:, None]).sum(0)
    torch.testing.assert_close(z[0, 0].double(), ref, atol=0.009, rtol=0.025)
    return dict(kind="combine", rows=rows, splits=splits, samples_us=samples(run))


def collect(out):
    from vllm.vllm_flash_attn.cute import interface

    props = torch.cuda.get_device_properties(0)
    if "B200" not in props.name:
        raise ValueError("requires B200")
    torch.manual_seed(13281)
    rows = []
    for qt, kn in [(127, 128), (255, 128), (255, 64)]:
        for n in (1, 16, 64, 148, 296, 592):
            for depth in (2, 4, 7, 16, 32):
                rows.append(worker(n, qt, kn * depth, kn, shared=True))
            # Short K and diagonal/tail control. For kn=64 the split worker
            # may have fewer valid keys than Q rows, which FA4 predicates.
            rows.append(worker(n, qt, kn, kn, shared=True))
            for depth in (4, 16):
                rows.append(worker(n, qt, kn * depth, kn, shared=False))
            if qt == 127:
                for size in (17, 65, 97):
                    rows.append(worker(n, size, size + 3, kn))
            print("calibrated", qt, kn, n, flush=True)
    for splits in (2, 4, 8):
        for count in (128, 1024, 8192, 32768):
            rows.append(combine(count, splits))
    persist(
        out,
        dict(
            device=props.name,
            uuid=str(props.uuid),
            sm=props.multi_processor_count,
            torch=torch.__version__,
            fa4_source_sha256=sha(interface.__file__),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    collect(p.parse_args().out)
