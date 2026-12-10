"""Profile one production FMHA launch per budget on the same long-KV input."""

import tempfile
from unittest.mock import patch
import flashinfer.decode
import torch
from benchmarks.flashinfer.vllm_local import operator


def run():
    case = dict(
        shape=[16, 16, 2, 1, 32767], window=0, phase="generation", cache_dtype="auto"
    )
    with (
        tempfile.TemporaryDirectory() as folder,
        torch.inference_mode(),
        operator(case, folder) as op,
    ):
        for budget in (64, 128):
            with patch.object(
                flashinfer.decode, "get_device_sm_count", return_value=budget
            ):
                op["combined"]()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push("page_ring_sample")
                op["core"]()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()


if __name__ == "__main__":
    run()
