"""Match FA4 entry boundaries and measure rectangular private-KV work across CTA waves."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
import vllm
from vllm.vllm_flash_attn.cute import interface
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_prefill import environment, get_mla_prefill_backend
from benchmarks.flashinfer.mla_split import trace
from harness.native import persist, sha
from harness.validation.mla_eval import verified
from harness.validation.mla_prefill import SUITE


def inputs(b, h, q, k, shared):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(b * q, h, 192, **opts)
    g = 1 if shared else h
    key = torch.randn(b * k, g, 192, **opts).expand(-1, h, -1)
    v = torch.randn(b * k, g, 256, **opts)[..., 128:].expand(-1, h, -1)
    cu = torch.arange(b + 1, dtype=torch.int32, device="cuda")
    return x, key, v, cu * q, cu * k


def direct(x, key, v, cq, ck, q, k, out=None):
    return interface._flash_attn_fwd(
        x,
        key,
        v,
        cu_seqlens_q=cq,
        cu_seqlens_k=ck,
        max_seqlen_q=q,
        max_seqlen_k=k,
        softmax_scale=192**-0.5,
        causal=True,
        num_splits=1,
        out=out,
    )[0]


def check(tensors, output, b, h, q, k):
    x, key, v, _, _ = tensors
    for t in (0, q // 2, q - 1):
        visible = max(0, k - q + t + 1)
        i = b - 1
        if visible:
            p = (
                key[i * k : i * k + visible, h - 1].double()
                @ x[i * q + t, h - 1].double()
                * 192**-0.5
            ).softmax(0)
            ref = p @ v[i * k : i * k + visible, h - 1].double()
        else:
            ref = torch.zeros(128, device="cuda", dtype=torch.float64)
        torch.testing.assert_close(
            output[i * q + t, h - 1].double(), ref, atol=0.009, rtol=0.025
        )


def entries(cfg):
    rows = []
    for b, h, q in [
        (1, 64, 48),
        (8, 8, 48),
        (2, 64, 112),
        (16, 8, 112),
        (2, 32, 240),
        (8, 8, 240),
        (2, 32, 640),
        (8, 8, 640),
        (1, 32, 1792),
        (4, 8, 1792),
    ]:
        args = inputs(b, h, q, q, False)
        x, key, v, cq, _ = args
        out = x.new_empty(b * q, h, 128)
        impl = get_mla_prefill_backend(cfg)(h, 192**-0.5, 512, 128, 64, 128, cfg)
        impl.prepare_metadata(
            SimpleNamespace(
                query_start_loc=cq,
                max_query_len=q,
                query_lens_cpu=torch.full((b,), q, dtype=torch.int32),
                output_dtype=x.dtype,
            )
        )

        def run_entry(entry, buf):
            if entry == "vllm":
                return impl.run_prefill_new_tokens(
                    q=x, k=key, v=v, return_softmax_lse=False, out=buf
                )
            return direct(x, key, v, cq, cq, q, q, buf)

        cases = [(entry, buf) for entry in ("vllm", "direct") for buf in (None, out)]
        timings = {}
        for order in (cases, list(reversed(cases))):
            for entry, buf in order:

                def run():
                    return run_entry(entry, buf)

                label = entry + ("_allocated" if buf is None else "_reuse")
                check(args, run(), b, h, q, q)
                times = samples(run)
                if label not in timings:
                    timings[label] = dict(events=[], trace=trace(run)["forward"])
                timings[label]["events"].append(times)
        rows.append(dict(shape=[b, h, q], variants=timings))
    return rows


def calibration_shapes():
    specs = set()
    for q, k in ((24, 32), (72, 96), (120, 128), (248, 224)):
        for n in (
            1,
            16,
            64,
            128,
            147,
            148,
            149,
            295,
            296,
            297,
            591,
            592,
            593,
            1024,
            2048,
            8192,
        ):
            factors = [b for b in range(1, min(256, n) + 1) if n % b == 0]
            # Probe both layouts at identical logical work and concurrency.
            for b in {
                min(factors, key=lambda b: abs(n / b - 64)),
                min(factors, key=lambda b: abs(n / b - 4)),
            }:
                specs.add((b, n // b, q, k, False))
        for b, h in ((1, 128), (4, 32), (16, 8), (16, 128), (128, 16), (64, 128)):
            specs.add((b, h, q, k, False))
    for q in (384, 768, 1536, 3584, 7168, 14336, 28672):
        for k in (q // 2 + 96, q + 640, 5 * q // 4 + 32):
            for b, h in (
                (1, 1),
                (2, 2),
                (1, 8),
                (8, 1),
                (1, 32),
                (4, 8),
                (16, 2),
                (1, 128),
                (4, 32),
                (8, 16),
                (4, 128),
                (32, 16),
                (8, 128),
            ):
                if b * h * q <= 2**21 and b * h * q * k <= 2**38:
                    specs.add((b, h, q, k, False))
                    if h > 1 and q in (768, 3584, 7168) and k == q + 640:
                        specs.add((b, h, q, k, True))
    return sorted(specs, key=lambda x: (x[2], x[3], x[0] * x[1], x[0], x[4]))


def collect(out):
    props = torch.cuda.get_device_properties(0)
    suite = verified(SUITE / "prefill_nonsplit.json")
    torch.manual_seed(211671)
    with environment() as cfg:
        diagnostics = entries(cfg)
    if {tuple(r["shape"]) for r in diagnostics}.intersection(
        map(tuple, suite["holdout"])
    ):
        raise ValueError("boundary diagnostic overlaps blind suite")
    rows = []
    for i, (b, h, q, k, shared) in enumerate(calibration_shapes()):
        args = inputs(b, h, q, k, shared)

        def run(args=args, q=q, k=k):
            return direct(*args, q, k)

        check(args, run(), b, h, q, k)
        rows.append(
            dict(
                shape=[b, h, q, k],
                shared=shared,
                samples_us=samples(run),
                kernel=trace(run)["forward"],
                verified=True,
            )
        )
        del run, args
        if i % 40 == 0:
            print("rectangles", i + 1, flush=True)
    persist(
        out,
        dict(
            device=props.name,
            uuid=str(props.uuid),
            sm=props.multi_processor_count,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            vllm=vllm.__version__,
            suite_id=suite["id"],
            fa4_sha256=sha(interface.__file__),
            probe_sha256=sha(__file__),
            entries=diagnostics,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    collect(parser.parse_args().out)
