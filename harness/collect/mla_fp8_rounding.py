"""Localize the historical FP8 error against FP64 evaluated on encoded inputs."""

import inspect

import torch

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer import mla_fp8 as bench
from harness.native import persist
from harness.validation.mla_confirmation import RAW


def values(f):
    return inspect.getclosurevars(f).nonlocals


def collect():
    b, h, k = 128, 32, 8
    with bench.environment():
        torch.manual_seed(9541)
        bf, fp = bench.paired(b, h, k, bench.quantizer())
        check = fp[1]()
        ctx = values(fp[1])
        raw = values(bf[1])
        out = fp[0]["total"]()
        miss = []
        for i, j in ((0, 0), (b - 1, h - 1)):
            ids = ctx["table"][i, :1].long()
            kv = (
                ctx["storage"]
                .view(torch.uint8)[ids]
                .view(bench.FP8)
                .reshape(-1, 576)[:k]
                .double()
                * bench.KS
            )
            q = ctx["q"][i, j].double() * bench.QS
            weights = (kv @ q * 192**-0.5).softmax(0)
            ref = weights @ kv[:, :512]
            original = raw["storage"][ids].reshape(-1, 576)[:k].double()
            physical = (original @ raw["q"][i, j].double() * 192**-0.5).softmax(
                0
            ) @ original[:, :512]
            actual = out[i, j].double()
            for index in (
                (~torch.isclose(actual, ref, atol=0.045, rtol=0.07))
                .nonzero()
                .flatten()
                .tolist()
            ):
                miss.append(
                    dict(
                        batch=i,
                        head=j,
                        channel=index,
                        bf16_inputs_fp64=float(physical[index]),
                        encoded_inputs_fp64=float(ref[index]),
                        rounded_output_bf16=float(ref[index].bfloat16()),
                        native=float(actual[index]),
                        limit=float(0.045 + 0.07 * abs(ref[index])),
                    )
                )
    obj = dict(
        seed=9541,
        element_check=check,
        misses=miss,
        assertions="quantized Q and newly written KV matched byte-for-byte; reference uses decoded E4M3 inputs and FP64 softmax/PV",
    )
    persist(RAW / "fp8_rounding_witness.json", dict(obj, id=digest(obj)))


if __name__ == "__main__":
    collect()
