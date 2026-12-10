"""Isolate V4.1 MXFP8 window-only prefill stages on B200."""

import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import vllm
import vllm.models.deepseek_v41.nvidia.flashmla as kernel
from vllm.v1.worker.workspace import init_workspace_manager
from benchmarks.vllm.v41_prefill import Case
from harness.collect.graph_time import sample
from harness.native import persist


def collect():
    if torch.cuda.get_device_name() != "NVIDIA B200" or vllm.__version__ != "0.32.0":
        raise ValueError("expected B200 vLLM 0.32")
    init_workspace_manager(torch.device("cuda", 0))
    samples = []
    for b, q in (
        (1, 3),
        (1, 29),
        (1, 113),
        (1, 277),
        (3, 11),
        (3, 91),
        (5, 47),
        (5, 139),
    ):
        for past in (0, 367, 1961):
            c = Case(0, [(past, q)] * b, 512)
            stages = []

            def record(fn, name, *args, **kw):
                result = fn(*args, **kw)
                stages.append((name, partial(fn, *args, **kw)))
                return result

            with ExitStack() as patcher:
                for name in (
                    "dequantize_and_gather_k_cache",
                    "combine_topk_swa_indices",
                    "flash_mla_sparse_fwd",
                ):
                    fn = getattr(kernel, name)
                    patcher.enter_context(
                        patch.object(kernel, name, partial(record, fn, name))
                    )
                c.run()
            samples.append(
                dict(
                    b=b,
                    q=q,
                    past=past,
                    stages=[dict(name=k, samples_us=sample(fn)) for k, fn in stages],
                )
            )
    return dict(
        rows=samples,
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    with torch.inference_mode():
        persist(parser.parse_args().out, collect())
