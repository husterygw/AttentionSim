"""Measure frozen prepared V4 decode shapes in a warmed CUDA Graph on B200."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import vllm

from benchmarks.vllm.v4_decode import Case
from harness.collect.mla_gated import capture, trace
from harness.native import persist, sha
from harness.validation.v4_decode import LOCK, PROFILE, ROOT, SUITE


from harness.collect.graph_time import sample


def collect(lock):
    frozen = json.loads(lock.read_text())
    if (
        frozen["profile_sha256"] != sha(PROFILE)
        or frozen["suite_sha256"] != sha(SUITE)
        or frozen["solver_sha256"] != sha(ROOT / "attention_sim/paths/deepseek_v4/prepared_decode.py")
    ):
        raise ValueError("prediction inputs changed after freeze")
    device = torch.cuda.get_device_properties(0)
    if device.name != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("requires B200 and vLLM 0.32.0")
    rows = []
    with TemporaryDirectory() as tmp:
        for i, c in enumerate(frozen["cases"]):
            past = c["past"]
            raw = [min(n + 1, 128) for n in past]
            comp = [(n + 1) // 128 for n in past] if c["variant"] == "hca" else None
            offsets = [(n + 1 - r) % 64 for n, r in zip(past, raw)]
            case = Case(raw, comp, offsets, past=past, seed=61003 + i // 2)
            error = case.verify()
            times = sample(case.run)
            events = trace(capture(case.run), Path(tmp))
            counts = case.sched.num_splits
            splits = counts.diff().tolist() if counts is not None else [1] * len(past)
            if splits != c["splits"] or ("combine" in events[-1]["name"].lower()) != (
                c["route"] == "split"
            ):
                raise ValueError("native planner or kernel differs from frozen route")
            rows.append(
                {
                    "variant": c["variant"],
                    "past": past,
                    "splits": splits,
                    "trace": events,
                    "backend": case.backend,
                    "max_abs": error,
                    "samples_us": times,
                }
            )
            if i % 20 == 0:
                print("verified", i + 1, "of", len(frozen["cases"]), flush=True)
    return {
        "frozen_sha256": sha(lock),
        "device": device.name,
        "uuid": str(device.uuid),
        "sm": device.multi_processor_count,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "rows": rows,
    }


def traffic():
    """Validate the prepared window against the native builder; mark only the core."""
    from vllm.v1.attention.backends.mla.sparse_swa import (
        _COMPUTE_SWA_INDICES_AND_LENS_KERNEL,
    )

    for variant, past in (
        ("swa", [8192] * 8),
        ("hca", [8192] * 8),
        ("hca", [131072] * 8),
        ("hca", [0, 126, 127, 128, 255, 65663]),
    ):
        raw = [min(n + 1, 128) for n in past]
        c = Case(
            raw,
            [(n + 1) // 128 for n in past] if variant == "hca" else None,
            [(n + 1 - r) % 64 for n, r in zip(past, raw)],
            past=past,
        )
        b = len(past)
        # Reconstruct full logical block table. Only the pages of the last window
        # exist in our fixture; inaccessible history is poisoned with -1.
        table = c.window_table.new_full((b, max(past) // 64 + 1), -1)
        for i, (n, r) in enumerate(zip(past, raw)):
            first, last = (n + 1 - r) // 64, n // 64
            table[i, first : last + 1] = c.window_table[i, : last - first + 1]
        ids = torch.empty_like(c.swa.decode_swa_indices)
        lens = torch.empty_like(c.swa.decode_swa_lens)
        seq = torch.tensor(past, dtype=torch.int32, device="cuda") + 1
        starts = torch.arange(b + 1, dtype=torch.int32, device="cuda")
        _COMPUTE_SWA_INDICES_AND_LENS_KERNEL(
            ids,
            lens,
            128,
            128,
            lens,
            lens,
            starts,
            seq,
            starts[:-1],
            c.swa.is_valid_token,
            table,
            64,
            torch.zeros_like(seq),
            num_tokens=b,
            token_offset=0,
        )
        torch.testing.assert_close(ids, c.swa.decode_swa_indices)
        torch.testing.assert_close(lens, c.swa.decode_swa_lens)
        for _ in range(8):
            c.run()
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range(f"v4_{variant}_{b}_{max(past)}"):
            c.run()
        torch.cuda.synchronize()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?", type=Path)
    p.add_argument("--traffic", action="store_true")
    p.add_argument("--lock", type=Path, default=LOCK)
    a = p.parse_args()
    with torch.inference_mode():
        if a.traffic:
            traffic()
        elif a.out is not None:
            persist(a.out, collect(a.lock))
        else:
            p.error("provide an output file or --traffic")
