"""Isolate hot B200 projection weights and concurrent input/gate streams."""

import torch

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer import mla_gated as bench
from benchmarks.flashinfer.mla import samples
from harness.native import persist
from harness.validation.mla_confirmation import RAW


def collect():
    rows = []
    with bench.runtime() as cfg:
        for h in (12, 24, 48, 96):
            torch.manual_seed(8711 + h)
            op = bench.layer(cfg, h)
            for b in (2, 9, 41, 143, 399, 511, 512, 513):
                c = bench.Case(cfg, op, b, 11)
                with c.context():
                    ops = c.stages()
                    fs = {k: v for k, v in ops.items() if k.endswith("_proj")}
                    if b < 512:
                        aux = torch.cuda.Stream()

                        def paired():
                            main = torch.cuda.current_stream()
                            aux.wait_stream(main)
                            with torch.cuda.stream(aux):
                                ops["gate_proj"]()
                            ops["input_proj"]()
                            main.wait_stream(aux)

                        fs["fork"] = paired
                    rows.append(
                        dict(
                            b=b, h=h, kv=11, us={s: samples(fn) for s, fn in fs.items()}
                        )
                    )
    obj = dict(
        rows=rows,
        device=torch.cuda.get_device_name(),
        protocol="isolated hot stage and concurrent two-stream input+gate projections; geometry distinct from module holdouts",
    )
    persist(RAW / "gated_hot_projections.json", dict(obj, id=digest(obj)))


if __name__ == "__main__":
    collect()
