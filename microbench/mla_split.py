"""B200 rectangular causal FA4 split workers, matched controls, and standalone leaf probes."""

import argparse
from pathlib import Path
import torch
import vllm
from vllm.vllm_flash_attn.cute import interface
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_split import capture, trace
from harness.native import persist, sha


def probe(b, h, q, k, reserved):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(b * q, h, 192, **opts)
    key = torch.randn(b * k, h, 192, **opts)
    value = torch.randn(b * k, h, 256, **opts)[..., 128:]
    cq = torch.arange(b + 1, dtype=torch.int32, device="cuda") * q
    ck = torch.arange(b + 1, dtype=torch.int32, device="cuda") * k

    def run(splits=reserved):
        return interface._flash_attn_fwd(
            x,
            key,
            value,
            cu_seqlens_q=cq,
            cu_seqlens_k=ck,
            max_seqlen_q=q,
            max_seqlen_k=k,
            softmax_scale=192**-0.5,
            causal=True,
            tile_mn=(128, 64),
            num_splits=splits,
        )[0]

    out, c = capture(run)
    if c["reserved"] != reserved:
        raise ValueError(
            f"forced vs selected split mismatch {reserved} {c['reserved']}"
        )
    # Re-run the standalone combine with the actual partial layout and dynamic metadata.
    partial, lse, z = c["partials"]
    c["combine"]()
    ctrl = run(1)
    for i in {0, b - 1}:
        for t in {0, q // 2, q - 1}:
            count = k - q + t + 1
            if count <= 0:
                continue
            j = -1
            prob = (
                key[i * k : i * k + count, j].double()
                @ x[i * q + t, j].double()
                * 192**-0.5
            ).softmax(0)
            ref = prob @ value[i * k : i * k + count, j].double()
            for result in (z, ctrl):
                torch.testing.assert_close(
                    result[i * q + t, j].double(), ref, atol=0.009, rtol=0.025
                )
    return dict(
        shape=[b, h, q, k],
        reserved=reserved,
        active=c["active"],
        verified=True,
        partial_stride=list(partial.stride()),
        lse_stride=list(lse.stride()),
        prepare_us=samples(c["prepare"]),
        combine_us=samples(c["combine"]),
        stages=trace(run),
        control=trace(lambda: run(1)),
    )


def collect(out):
    props = torch.cuda.get_device_properties(0)
    if "B200" not in props.name:
        raise ValueError("B200 required")
    torch.manual_seed(8921)
    rows = []
    for b, h, queries, s in [
        (1, 1, (8173, 8993, 9437), 4),
        (1, 1, (9983, 11467, 12491), 3),
        (1, 1, (13307, 15767, 18251), 2),
        (1, 2, (8117, 8789, 9371), 2),
        (2, 1, (8117, 8789, 9371), 2),
    ]:
        for q in queries:
            for k in (q + 193, q + 2309, q + 6141):
                rows.append(probe(b, h, q, k, s))
            print(b, h, q, s, flush=True)
    persist(
        out,
        dict(
            device=props.name,
            uuid=str(props.uuid),
            sm=props.multi_processor_count,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            vllm=vllm.__version__,
            fa4_sha256=sha(interface.__file__),
            collector_sha256=sha(__file__),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    collect(p.parse_args().out)
