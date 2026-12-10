"""B200 AB25 and K3-specific fused preparation, BMM layout and CuTe core probes."""

import argparse
from pathlib import Path
import torch
import vllm
from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_gated import Case, layer, runtime
from harness.native import persist

HEADS = (12, 24, 48, 96)
STAGES = ("norm", "q_absorb", "pack_cache", "v_up", "gate_mul")


def collect(out):
    rows = []
    torch.manual_seed(2512)
    with runtime() as cfg:
        for h in HEADS:
            op = layer(cfg, h)
            # Gate logits become a strided slice of the fused projection at B=512.
            for b in (
                1,
                2,
                3,
                6,
                8,
                12,
                24,
                48,
                96,
                192,
                384,
                511,
                512,
                640,
                768,
                1024,
            ):
                case = Case(cfg, op, b, 17)
                with case.context():
                    stages = case.stages()
                    values = {s: samples(stages[s]) for s in STAGES}
                rows.append(
                    dict(
                        shape=[b, h, 17],
                        kind="operators",
                        split="test" if b in (3, 12, 48, 192, 640) else "train",
                        samples=values,
                    )
                )
            # The 24- and 96-head fallback has a different kernel and reduction.
            if h in (24, 96):
                for b in (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
                    for k in (1, 129, 513, 2049, 8193):
                        if b * k > 160000 and k > 129:
                            continue
                        case = Case(cfg, op, b, k)
                        with case.context():
                            core = case.stages()["core"]
                            timing = samples(core)
                        rows.append(
                            dict(
                                shape=[b, h, k],
                                kind="cute_core",
                                split="train",
                                samples={"core": timing},
                            )
                        )
            print("finished head", h, flush=True)
    doc = dict(
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
        rows=rows,
    )
    persist(out, dict(doc, id=digest(doc)))


def epilogue(out):
    """Compare the native fused gate with separate BF16 sigmoid and multiply."""
    from vllm.models.kimi_k3.nvidia.mla import _gate_sigmoid_mul
    from benchmarks.flashinfer.mla_gated import OPTS

    rows = []
    torch.manual_seed(2501)
    with runtime():
        for h in (12, 96):
            width = 128 * h
            for b in (1, 64, 512):
                value = torch.randn(b, width, **OPTS)
                pack = torch.randn(b, width + (2112 if b >= 512 else 0), **OPTS)
                gate = pack[:, -width:]
                sigmoid = torch.sigmoid(gate)

                def fused():
                    return _gate_sigmoid_mul(value, gate)

                def separate():
                    return value * torch.sigmoid(gate)

                reference = value.double() * gate.double().sigmoid()
                for fn in (fused, separate):
                    torch.testing.assert_close(
                        fn().double(), reference, rtol=0.009, atol=0.001
                    )
                ops = dict(
                    sigmoid=lambda: torch.sigmoid(gate),
                    mul=lambda: value * sigmoid,
                    separate=separate,
                    fused=fused,
                )
                rows.append(
                    dict(
                        batch=b,
                        heads=h,
                        gate_stride=list(gate.stride()),
                        samples_us={name: samples(fn) for name, fn in ops.items()},
                    )
                )
    doc = dict(
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
        rows=rows,
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--epilogue", action="store_true")
    args = parser.parse_args()
    (epilogue if args.epilogue else collect)(args.out)
