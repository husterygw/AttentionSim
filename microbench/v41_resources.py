"""Independent B200 throughput and graph primitive measurements, no layer inputs."""

import argparse
from pathlib import Path

import torch
import triton
import triton.language as tl

from microbench.v41_layout import save


@triton.jit
def _scalar(x, y, a, steps: tl.constexpr):
    ids = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    v = tl.load(x + ids)
    for _ in tl.static_range(steps):
        v = tl.fma(v, a, 1.0)
    tl.store(y + ids, v)


def measure(op, reps):
    for _ in range(5):
        op()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(reps):
            op()
    for _ in range(5):
        graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for _ in range(21):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / reps)
    return times


@torch.inference_mode()
def run():
    import flashinfer
    import vllm

    torch.manual_seed(522)
    props = torch.cuda.get_device_properties(0)
    if props.name != "NVIDIA B200" or props.major != 10:
        raise ValueError("requires NVIDIA B200")
    primary, aux = torch.cuda.Stream(), torch.cuda.Stream()
    x, y = torch.zeros(2, device="cuda").unbind()

    def fork():
        aux.wait_stream(primary)
        with torch.cuda.stream(aux):
            y.add_(1)
        primary.wait_stream(aux)

    with torch.cuda.stream(primary):
        primary.wait_stream(torch.cuda.default_stream())
        n = 4096
        a, b = torch.randn((2, n, n), device="cuda", dtype=torch.bfloat16).unbind()
        c = torch.empty_like(a)
        xf = flashinfer.mxfp8_quantize(a)
        yf = flashinfer.mxfp8_quantize(b)
        times = {}
        times["bf16"] = measure(lambda: torch.mm(a, b.T, out=c), 8)
        times["mxfp8"] = measure(
            lambda: flashinfer.mm_mxfp8(xf[0], yf[0].T, xf[1], yf[1], out=c, backend="cutlass"), 8
        )
        if not c.isfinite().all():
            raise ValueError("invalid MXFP8 benchmark")
        size, steps = 1 << 22, 256
        t = torch.rand(size, device="cuda")
        u = torch.empty_like(t)
        times["scalar"] = measure(lambda: _scalar[(size // 1024,)](t, u, 0.999, steps), 16)
        if not torch.allclose(u, t * 0.999**steps + (1 - 0.999**steps) / 0.001, rtol=0.0001):
            raise ValueError("invalid FMA benchmark")
        times["launch"] = measure(lambda: x.add_(1), 128)
        times["fork_join"] = measure(fork, 128)
    return {
        "device": props.name,
        "uuid": str(props.uuid),
        "torch": str(torch.__version__),
        "vllm": vllm.__version__,
        "sm": props.multi_processor_count,
        "work": {"bf16": 2 * n**3, "mxfp8": 2 * n**3, "scalar": size * steps * 2},
        "samples_us": times,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    save(parser.parse_args().out, run())
