"""Independent TP1 projection, state and layout probes. Never times a complete attention layer."""

import argparse
from pathlib import Path
from statistics import median
import torch
from torch.nn.functional import linear
from harness.collect.mla_worker_decode import kernel_timings
from harness.native import persist


def measure(fn, prefix=None):
    events = kernel_timings(fn, prefix, launch_details=True)
    # All predecessors here are one in-place cache sweep. Their time is excluded.
    if prefix:
        if "add" not in events[0]["kernel"]:
            print(events, flush=True)
            raise ValueError("unexpected eviction operation")
        events = events[1:]
    if not events:
        raise ValueError("no probe kernels")
    return [
        dict(name=e["kernel"][:100], samples=e["samples_us"], grid=e["launch"].get("grid")) for e in events
    ]


def states(f, evict):
    from vllm.model_executor.layers.mamba.ops.gather_initial_states import gather_initial_states

    h, stride = (96, 1628160) if f == "kda" else (32, 536576)
    rows = []
    for b in (1, 3, 5, 8):
        slots = torch.empty_strided((b + 1, h, 128, 128), (stride, 16384, 128, 1), device="cuda").normal_()
        table = torch.arange(b, 0, -1, dtype=torch.int32, device="cuda")
        out = torch.randn(b, h, 128, 128, device="cuda")

        def put():
            slots[table] = out

        put()
        torch.testing.assert_close(slots[table], out)
        row = dict(b=b, put=measure(put, evict), hot_put=measure(put))
        for init in (False, True):
            has = torch.full((b,), init, device="cuda", dtype=torch.bool)

            def read():
                if f == "kda":
                    return gather_initial_states(slots, table, has)
                data = slots[table]
                data[~has] = 0
                return data

            torch.testing.assert_close(read(), out if init else torch.zeros_like(out))
            row["read" if init else "zero"] = measure(read, evict)
            if init:
                row["hot_read"] = measure(read)
        rows.append(row)
    return rows


def prepare():
    from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep

    rows = []
    for n in (8, 192, 1536, 6144):
        bf = dict(device="cuda", dtype=torch.bfloat16)
        x = torch.randn(n, 8192, **bf)
        ab = torch.randn(n, 64, **bf)
        b, a = [v.contiguous() for v in ab.chunk(2, -1)]
        decay = torch.zeros(32, device="cuda")
        dt = torch.zeros(32, **bf)
        out = torch.empty(n, 4096, **bf)

        def pack():
            return fused_post_conv_prep(x, a, b, decay, dt, 16, 128, 128, True, False)

        q, k, v, g, beta = pack()
        if not all(torch.isfinite(t).all() for t in (q, k, v, g, beta)):
            raise ValueError("invalid prep")
        rows.append(
            dict(
                n=n,
                pack=measure(pack),
                exp=measure(lambda: g.exp()),
                clear=measure(lambda: out.zero_()),
                copy=measure(lambda: out.copy_(v.view(n, -1))),
            )
        )
    return rows


def weights(f):
    roles = (
        [(49376, 7168), (12288, 128), (7168, 12288)]
        if f == "kda"
        else [(12288, 4096), (64, 4096), (4096, 4096)]
    )
    rows = []
    for n, k in roles:
        bf = dict(device="cuda", dtype=torch.bfloat16)
        w = [torch.empty(n, k, **bf).normal_(std=0.01) for _ in range(6)]
        for m in (1, 4, 16, 48, 112, 352, 1024, 4096):
            x = torch.randn(m, k, **bf)

            def operation(weights):
                for i in order:
                    linear(x, weights[i])

            metrics = {}
            for label, order in [("same", [0] * 6), ("rotating", range(6))]:
                events = measure(lambda w=w: operation(w))
                count, extra = divmod(len(events), 6)
                if extra or any(e["name"] != events[i % count]["name"] for i, e in enumerate(events)):
                    raise ValueError("projection launch sequence changed")
                metrics[label] = [sum(e["samples"][i] for e in events) / 6 for i in range(5)]
            rows.append(dict(m=m, n=n, k=k, kernels=[e["name"] for e in events[:count]], **metrics))
            print(f, m, n, k, *(round(median(v), 2) for v in metrics.values()), flush=True)
        del w
    return rows


if __name__ == "__main__":
    import vllm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["kda", "gdn"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if vllm.__version__ != "0.32.0" or torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("expected B200 and vLLM 0.32.0")
    with torch.inference_mode():
        torch.manual_seed(893)
        a = torch.zeros(256 << 20, device="cuda", dtype=torch.uint8)
        f = args.family
        persist(
            args.out,
            dict(
                family=f,
                device="b200",
                vllm=vllm.__version__,
                states=states(f, lambda: a.add_(1)),
                prepare=prepare() if f == "gdn" else [],
                weights=weights(f),
            ),
        )
