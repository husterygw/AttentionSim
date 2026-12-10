"""Keep queries and logical KV identical while switching the physical prefix pages."""

from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from flashinfer.mla import _core

from attention_sim.hardware.loader import digest
from benchmarks.flashinfer import mla_fp8, mla_projected
from benchmarks.flashinfer.mla import samples
from harness.collect.mla_gated import capture, trace
from harness.native import persist
from harness.validation.mla_eval import verified
from harness.validation.mla_confirmation import RAW
from harness.validation.mla_residency import LOCK


def collect():
    lock = verified(LOCK)
    rows = []
    with mla_fp8.environment(), TemporaryDirectory() as temp:
        quant = mla_fp8.quantizer()
        for i, c in enumerate(lock["rows"]):
            b, h, k = c["shape"]
            for fp in (False, True):
                torch.manual_seed(27039 + i)
                op = mla_projected.Decode(b, h, k, fp, quant)
                check = op.verify()
                modes = (
                    ("private", "shared")
                    if c["split"] == "historical"
                    else ("private",)
                )
                pages = ceil(k / 64)
                if len(modes) == 2:
                    # Identical bytes at independent physical addresses. Last page remains private.
                    table = op.table[:, : pages - 1].long()
                    data = op.cache.view(torch.uint8)
                    template = data[table[0]].clone()
                    for ids in table[1:]:
                        data[ids] = template
                    reference = op.core().clone()
                for mode in modes:
                    if mode == "shared":
                        op.table[:, : pages - 1] = op.table[0, : pages - 1].clone()
                        torch.testing.assert_close(reference, op.core(), atol=0, rtol=0)
                    for sm in (32, 148):
                        with patch.object(
                            _core, "get_device_sm_count", return_value=sm
                        ):
                            row = dict(
                                shape=c["shape"],
                                dtype="fp8" if fp else "bf16",
                                split=c["split"],
                                placement=mode,
                                sm=sm,
                                check=check,
                                core_us=samples(op.core),
                                kernel_trace=trace(capture(op.core), Path(temp)),
                            )
                            if mode == "private" and sm == 148:
                                row["projected_us"] = samples(op.run)
                            rows.append(row)
                del op
    obj = dict(forecast_id=lock["id"], device=torch.cuda.get_device_name(), rows=rows)
    persist(RAW / "compact_confirmation.json", dict(obj, id=digest(obj)))


if __name__ == "__main__":
    collect()
