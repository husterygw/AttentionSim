"""Collect fresh BF16 compute, normalization, device copy and paged gather primitives on supported GPUs."""

import argparse
from pathlib import Path
from statistics import median


def classify(name, capability):
    name = name.lower()
    for token, cc, arch in (
        ("a800", (8, 0), "sm80"),
        ("h200", (9, 0), "sm90"),
        ("b200", (10, 0), "sm100"),
        ("b300", (10, 3), "sm103"),
        ("rtx pro 6000", (12, 0), "sm120"),
    ):
        if token in name and tuple(capability) == cc:
            return arch
    raise ValueError(f"unclassified GPU {name} compute capability {capability}")


def collect():
    import torch
    import torch.nn.functional as F
    from harness.collect.graph_time import sample
    from attention_sim.hardware.loader import digest

    dev = torch.cuda.get_device_properties(0)
    arch = classify(dev.name, (dev.major, dev.minor))
    torch.manual_seed(9127)
    dev_opts = dict(device="cuda", dtype=torch.bfloat16)
    rows = []

    def record(name, work, unit, fn):
        fn()
        times = sample(fn)
        rows.append(
            dict(
                primitive=name,
                work=work,
                unit=unit,
                samples_us=times,
                work_per_us=work / median(times),
            )
        )

    for n in (512, 2048, 4096):
        a = torch.randn((n, n), **dev_opts)
        b = torch.randn_like(a)
        out = torch.empty_like(a)
        record("bf16_mm", 2 * n**3, "FLOP", lambda: torch.mm(a, b, out=out))
        torch.testing.assert_close(
            out[0, :16].float(),
            (a[0].float() @ b[:, :16].float()).bfloat16().float(),
            rtol=0.015,
            atol=0.6,
        )
    for num_rows in (512, 8192, 131072):
        a = torch.randn(num_rows, 512, **dev_opts)
        out = torch.empty_like(a)
        record("copy", 2 * a.numel() * a.element_size(), "bytes", lambda: out.copy_(a))
        assert torch.equal(out, a)
        ids = torch.randperm(num_rows, device="cuda")
        record(
            "gather_rows",
            2 * a.numel() * a.element_size() + ids.numel() * ids.element_size(),
            "bytes",
            lambda: torch.index_select(a, 0, ids, out=out),
        )
        assert torch.equal(out[:16], a[ids[:16]])

        def norm():
            return F.softmax(a, dim=-1, dtype=torch.float32)

        record("softmax_fp32", a.numel(), "scores", norm)
        torch.testing.assert_close(
            norm()[:1].double(), a[:1].double().softmax(-1), rtol=2e-5, atol=1e-8
        )
    result = dict(
        device=dev.name,
        architecture=arch,
        sm_count=dev.multi_processor_count,
        uuid=str(dev.uuid),
        l2_bytes=dev.L2_cache_size,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        scope="PyTorch BF16 primitive inventory; eight calls per graph, seven events; warm replay",
        rows=rows,
    )
    return dict(result, id=digest(result))


if __name__ == "__main__":
    from harness.native import persist

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    persist(parser.parse_args().out, collect())
