"""Native graph controls for RM19. Import only shape columns from ops_simu."""

import argparse
from math import ceil
from pathlib import Path

from attention_sim.hardware.loader import read_profile
from harness.native import persist, sha

HEADS = {"kda": (12, 24, 48, 96), "gdn": (16, 32, 48, 64)}


def archive(root, family):
    import pyarrow.parquet as pq

    (source,) = (root / "data" / family / "calibration/b200_sxm/vllm").glob("*/*.parquet")
    rows = pq.read_table(
        source,
        columns=["phase", "batch_size", "seq_len", "num_k_heads", "num_v_heads", "head_k_dim", "head_v_dim"],
    ).to_pylist()
    shapes = set()
    for row in rows:
        if row["phase"] == "generation" and row["seq_len"] == 1:
            heads = row["num_v_heads"]
            if (row["head_k_dim"], row["head_v_dim"], row["num_k_heads"]) != (
                128,
                128,
                16 if family == "gdn" else heads,
            ) or heads not in HEADS[family]:
                raise ValueError("unknown archive geometry")
            shapes.add((heads, row["batch_size"]))
    return dict(source=str(source.relative_to(root)), sha256=sha(source), shapes=sorted(shapes))


def fixture(family, b, h):
    if family == "kda":
        from benchmarks.vllm.kda_fused import Case

        case = Case(b, h, 256)
        return case, case.core
    from benchmarks.vllm.gdn_packed import Case

    case = Case(b, h, 256)
    return case, lambda: case.core(case.flat, *case.data[-2:])


def check(family, h):
    import torch

    case, _ = fixture(family, 3, h)
    history = case.conv if family == "kda" else case.history
    sentinel = [x[0].clone() for x in (case.state, history)]
    errors = []
    for _ in range(2):
        errors.append(case.verify())
        # verify restores the inputs. Advance one actual version before
        # using the updated history and FP32 state as the next reference.
        case.run()
        for old, current in zip(sentinel, (case.state, history), strict=True):
            torch.testing.assert_close(old, current[0], rtol=0, atol=0)
    return dict(heads=h, max_abs_output_error=errors, reserved_slot_unchanged=True)


def measure(family, h, b, sweep):
    import torch
    from harness.collect.mla_worker_decode import kernel_timings

    case, core = fixture(family, b, h)
    row = dict(batch=b, heads=h, samples_us={})
    modes = ["hot", "cold", "rotating"] if b <= 64 else ["hot"]
    for mode in modes:
        prepare = None
        if mode == "cold":
            prepare = sweep.sum
        elif mode == "rotating":
            # One priming call then 4 warmup + 5 measured replays. At most
            # ten distinct slots are needed even for a sub-L2 working set.
            ring = min(10, max(2, ceil(sweep.numel() * 4 / (b * h * 65536))))
            row["ring"] = ring

            def expand(tensor):
                return torch.cat([tensor[:1], *([tensor[1:]] * ring)])

            case.state = expand(case.state)
            if family == "kda":
                case.conv = expand(case.conv.transpose(1, 2)).transpose(1, 2)

            def prepare():
                case.ids.sub_(1).add_(b).remainder_(b * ring).add_(1)

            sweep.sum()
        stage = kernel_timings(core, prepare, launch_details=True)[-1]
        if stage["launch"] != row.setdefault("launch", stage["launch"]):
            raise ValueError("launch changed with residency")
        row["samples_us"][mode] = stage["samples_us"]
        row["kernel"] = stage["kernel"].split("(")[0] if family == "gdn" else stage["kernel"].split("<")[0]
    if not torch.isfinite(case.out).all():
        raise ValueError("nonfinite output")
    return row


def collect(root, family, confirm):
    from harness.validation.recurrent_panel import lock, NATIVE, GDN_NATIVE

    forecast_id = lock(family, False) if confirm else None
    import torch
    import vllm

    profile = read_profile("recurrent_resource.json")
    prop = torch.cuda.get_device_properties(0)
    if prop.name != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires local B200 vLLM 0.32.0")
    source = archive(root, family)
    shapes = set(source["shapes"])
    for h in HEADS[family]:
        for count in (
            prop.multi_processor_count // (1 if family == "kda" else 4),
            prop.L2_cache_size // 65536,
        ):
            shapes.update((h, b) for b in (count // h, count // h + 1) if 1 <= b <= 64)
    if confirm:
        shapes = {(h, b) for h in HEADS[family] for b in (GDN_NATIVE if family == "gdn" else NATIVE)}
    with torch.inference_mode():
        sweep = torch.ones(prop.L2_cache_size // 2, device="cuda")
        checks = [check(family, h) for h in HEADS[family]]
        rows = []
        for h, b in sorted(shapes):
            rows.append(measure(family, h, b, sweep))
            print(family, h, b, flush=True)
    return dict(
        family=family,
        forecast_id=forecast_id,
        profile_id=profile["id"],
        uuid=str(prop.uuid),
        vllm=vllm.__version__,
        archive=source,
        checks=checks,
        rows=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=HEADS)
    cli.add_argument("out", type=Path)
    cli.add_argument("--archive", type=Path, default=Path("../ops_simu"))
    cli.add_argument("--confirm", action="store_true")
    args = cli.parse_args()
    persist(args.out, collect(args.archive, args.family, args.confirm))
