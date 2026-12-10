"""Native evidence for the predeclared MLA cohorts. No archive timings are read."""

import argparse
import tempfile
from pathlib import Path

import flashinfer
import torch
import vllm

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer import (
    mla_chunk,
    mla_fp8,
    mla_gated,
    mla_prefill,
    mla_projected,
)
from benchmarks.flashinfer.mla import samples
from harness.collect.mla_gated import capture, timeline, trace
from harness.native import persist, sha
from harness.validation.mla_confirmation import LOCK, RAW
from harness.validation.mla_eval import verified


def decode(row, quant, folder):
    b, h, k = row["shape"]
    result = {}
    for dtype, (ops, verify) in zip(
        ("bf16", "fp8"), mla_fp8.paired(b, h, k, quant), strict=True
    ):
        result[dtype] = dict(
            check=verify(),
            us=samples(ops["core"]),
            trace=trace(capture(ops["core"]), folder),
        )
    proj = mla_projected.Projections(b, h)
    x = torch.randn(b, h, 512, **mla_projected.OPTS)
    result["bmm"] = dict(
        q_absorb=samples(proj.absorb), v_up=samples(lambda: proj.project_values(x))
    )
    return result


def collect(group, output):
    lock = verified(LOCK)
    if "B200" not in torch.cuda.get_device_name() or not vllm.__version__.startswith(
        "0.32."
    ):
        raise ValueError("expected B200 vLLM 0.32")
    rows = []
    env = dict(
        decode=mla_fp8.environment,
        chunk=mla_prefill.environment,
        gated=mla_gated.runtime,
    )
    with env[group]() as cfg, tempfile.TemporaryDirectory() as folder:
        quant = mla_fp8.quantizer() if group == "decode" else None
        op = None
        layers = {}
        for i, row in enumerate(r for r in lock["rows"] if r["suite"] == group):
            torch.manual_seed(4381 + (i // 4 if group == "chunk" else i))
            if group == "decode":
                result = decode(row, quant, Path(folder))
            elif group == "chunk":
                mode = row["dtype"]
                op = mla_chunk.Operator(
                    cfg,
                    row["shape"],
                    workspace=row["workspace"],
                    mode="bf16" if mode == "bf16" else "fp8_cache",
                    cache_scale=1 if mode == "bf16" else 0.25,
                )
                result = dict(
                    max_abs=op.verify(),
                    segments=len(op.plan()),
                    us={
                        s: samples(f)
                        for s, f in dict(
                            core=op.core,
                            forward_mha=op.forward,
                            total=op.total,
                            suffix=op.suffix,
                            history_first=lambda: op.history_attention(0),
                            gather_first=lambda: op.gather(op.context.chunks[0]),
                        ).items()
                    },
                )
                del op
            else:
                b, h, k = row["shape"]
                if h not in layers:
                    layers[h] = mla_gated.layer(cfg, h)
                op = layers[h]
                case = mla_gated.Case(cfg, op, b, k)
                with case.context():
                    stages = case.stages()
                    result = dict(
                        check=case.verify(),
                        us={
                            s: samples(f)
                            for s, f in dict(module=case.run, **stages).items()
                        },
                        timeline=timeline(case, stages)["fraction"],
                    )
                del case, op
            rows.append(dict(case=row, result=result))
            print(i, row["shape"], flush=True)
        diagnostics = []
        if group == "decode":
            old = verified(RAW / "fp8_decode.json")
            idx = next(
                i for i, r in enumerate(old["rows"]) if r["shape"] == [128, 32, 8]
            )
            for seed in (9510 + idx, 8042, 8043, 8044):
                torch.manual_seed(seed)
                (_, _), (_, check) = mla_fp8.paired(128, 32, 8, quant)
                diagnostics.append(dict(seed=seed, result=check()))
    obj = dict(
        forecast_id=lock["id"],
        rows=rows,
        diagnostics=diagnostics,
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
        flashinfer=flashinfer.__version__,
        collector=sha(__file__),
    )
    persist(output, dict(obj, id=digest(obj)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("decode", "chunk", "gated"))
    a = p.parse_args()
    collect(a.group, RAW / f"confirm_{a.group}.json")
