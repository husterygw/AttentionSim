"""AB15 BMM probes. Partition by the actual matrix shape (tokens, heads)."""

from pathlib import Path
import argparse
import torch
from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.flashinfer.mla_projected import Projections, OPTS
from harness.collect.mla_measure import launches
from harness.native import persist, sha

# Dense near small decode sizes, then cover aligned and non-aligned rows.
TRAIN = (
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
)
CHECK = (5, 7, 13, 20, 40, 72, 112, 160, 224, 320, 448, 640, 896)
Q_LENS = (1, 2, 4, 16, 64, 128)


def collect(out):
    if "B200" not in torch.cuda.get_device_name():
        raise ValueError("requires B200")
    rows = []
    torch.manual_seed(3174)
    for h in (1, 2, 4, 8, 16, 32, 64, 128):
        for i, m in enumerate(sorted(TRAIN + CHECK)):
            possible = [q for q in Q_LENS if m % q == 0]
            q = possible[(i + h) % len(possible)]
            op = Projections(m, h)
            x = torch.randn(m, h, 512, **OPTS)
            fns = dict(q_absorb=op.absorb, v_up=lambda: op.project_values(x))
            row = dict(
                batch=m // q,
                query_tokens=q,
                tokens=m,
                heads=h,
                partition="calibration" if m in TRAIN else "validation",
                strides=dict(
                    query=list(op.q.stride()),
                    w_uk=list(op.W_UK_T.stride()),
                    w_uv=list(op.W_UV.stride()),
                    value_output=list(op.out.view(m, h, 128).stride()),
                ),
                samples_us={s: samples(fn) for s, fn in fns.items()},
            )
            row["launches"] = {s: launches(fn) for s, fn in fns.items()}
            rows.append(row)
        print(h, flush=True)
    doc = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        rows=rows,
        source_sha=sha(__file__),
    )
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    collect(ap.parse_args().out)
