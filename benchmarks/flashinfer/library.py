"""FlashInfer BF16 device-only graph timing; outputs compared to an FP32 oracle."""

import json
from pathlib import Path
from statistics import median
import torch
import flashinfer

from harness.native import persist, sha


def run(suite, output):
    torch.manual_seed(20261207)
    rows = []
    for shape in json.loads(Path(suite).read_text())["backend_holdout"]:
        b, h, g, q, p = shape
        assert b == 1
        x, k, v = [
            torch.randn(size, device="cuda", dtype=torch.bfloat16)
            for size in [(q, h, 128), (p + q, g, 128), (p + q, g, 128)]
        ]
        if q == 1:

            def call():
                return flashinfer.single_decode_with_kv_cache(x[0], k, v)

            entry = "single_decode_with_kv_cache"
        else:

            def call():
                return flashinfer.single_prefill_with_kv_cache(x, k, v, causal=True)

            entry = "single_prefill_with_kv_cache"
        y = call().view(q, h, 128)
        # Test three rows, all heads, in FP32 to bound reference storage.
        ids = sorted({0, q // 2, q - 1})
        for row in ids:
            visible = p + row + 1
            for head in range(h):
                group = head // (h // g)
                logits = k[:visible, group].float() @ x[row, head].float() / 128**0.5
                expect = logits.softmax(0) @ v[:visible, group].float()
                torch.testing.assert_close(
                    y[row, head].float(), expect, atol=0.013, rtol=0.02
                )
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CUDA,
                torch.profiler.ProfilerActivity.CPU,
            ]
        ) as prof:
            call()
            torch.cuda.synchronize()
        kernels = sorted(
            {
                e.name
                for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            }
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(30):
                call()
        for _ in range(5):
            graph.replay()
        times = []
        for _ in range(7):
            a, z = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            graph.replay()
            z.record()
            z.synchronize()
            times.append(a.elapsed_time(z) * 1000 / 30)
        rows.append(
            dict(
                shape=shape,
                entry=entry,
                kernels=kernels,
                us=median(times),
                samples_us=times,
                verified=True,
            )
        )
    persist(
        output,
        dict(
            protocol="warm CUDA graph device time, allocations prepared",
            suite_sha256=sha(suite),
            torch=torch.__version__,
            flashinfer=flashinfer.__version__,
            device=str(torch.cuda.get_device_properties(0)),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
