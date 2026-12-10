"""Isolate the vLLM 0.24 DeepSeek V4 CSA indexer from the full TP1 module."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch
import torch, vllm
from benchmarks.vllm.v4_module import collector, layer, invocation
from harness.collect.graph_time import sample
from harness.native import persist, sha

ROOT = Path(__file__).resolve().parents[1]


def verify_selection(index, b, q, p):
    # Parallel radix top-k can return equal logits in a different order.
    # Check selected scores against an independent sort of the native logits.
    import vllm.model_executor.layers.sparse_attn_indexer as backend

    checked = []

    def verify_call(fn, which, *args, **kwargs):
        result = fn(*args, **kwargs)
        logits = args[0]
        if which == "prefill":
            starts, ends, selected = args[1:4]
        else:
            starts = None
            ends, selected = args[1:3]
            ends = ends.flatten()
        for row in sorted({0, len(selected) // 2, len(selected) - 1}):
            lo = int(starts[row]) if starts is not None else 0
            hi = int(ends[row])
            vals = logits[row, lo:hi].float()
            k = min(selected.shape[1], hi - lo)
            ids = selected[row].long()
            ids = ids[ids >= 0]
            if (
                len(ids) != k
                or len(ids.unique()) != k
                or (len(ids) and ids.max().item() >= hi - lo)
            ):
                raise ValueError(
                    f"invalid top-k IDs for {(b, q, p, which, row, lo, hi)}"
                )
            if k:
                torch.testing.assert_close(
                    vals[ids].sort(descending=True).values, vals.topk(k).values
                )
            checked.append(row)
        return result

    with ExitStack() as stack:
        for obj, name, mode in (
            (backend.ops, "top_k_per_row_prefill", "prefill"),
            (torch.ops._C, "cooperative_topk", "decode"),
            (torch.ops._C, "persistent_topk", "decode"),
        ):
            original = getattr(obj, name)
            stack.enter_context(
                patch.object(obj, name, partial(verify_call, original, mode))
            )
        out = index()[: b * q].clone()
    if not checked:
        # Short-context path directly enumerates every available compressed row.
        for j, ids in enumerate(out):
            valid = ids[ids >= 0].long().sort().values
            n = (p + j % q + 1) // 4
            torch.testing.assert_close(valid, torch.arange(n, device="cuda"))
    return len(checked)


def collect(action):
    if torch.cuda.get_device_name() != "NVIDIA B200" or not vllm.__version__.startswith(
        "0.24.0"
    ):
        raise ValueError("requires B200 and collector-compatible vLLM 0.24")
    lock = ROOT / "reports/b200/v4/indexer_frozen.json"
    if action == "measure":
        from harness.validation.v4_indexer import freeze

        forecast = json.loads(lock.read_text())
        if forecast != freeze():
            raise ValueError("forecast mismatch")
        cases = [(s["b"], s["q"], s["past"]) for s in forecast["cases"]]
    else:
        cases = [
            (b, q, p)
            for b, q in ((1, 1), (7, 1), (27, 1), (1, 7), (3, 31), (3, 73), (7, 81))
            for p in (0, 127, 979, 2763)
        ]
    rows = []
    collector._init_cuda("cuda:0")
    try:
        with layer("csa") as (m, conf):
            idx = m.indexer
            for b, q, p in cases:
                with invocation(m, conf, b, q, p) as (full, _, out):
                    captured = {}

                    def save(key, module, args):
                        captured[key] = partial(module, *args)

                    with ExitStack() as stack:
                        stack.enter_context(
                            idx.register_forward_pre_hook(partial(save, "index"))
                        )
                        stack.enter_context(
                            idx.indexer_op.register_forward_pre_hook(
                                partial(save, "op")
                            )
                        )
                        full()
                    index = captured["index"]
                    values = index()[: b * q].clone()
                    if torch.any((values < -1) | (values >= (p + q) // 4)).item():
                        raise ValueError(
                            f"invalid compressed index for shape {(b, q, p)}"
                        )
                    valid = values >= 0
                    if (p + q) // 4 > 0 and not valid.any().item():
                        raise ValueError(
                            "nonempty index pool returned no selected entries"
                        )
                    if action == "probe":
                        with patch.object(
                            idx.indexer_op, "forward", lambda *args: None
                        ):
                            prep = sample(index)
                        samples = dict(prepare=prep, select=sample(captured["op"]))
                    else:
                        samples = dict(indexer=sample(index))
                        verify_selection(index, b, q, p)
                    rows.append(
                        dict(
                            b=b,
                            q=q,
                            past=p,
                            samples_us=samples,
                            selected=int(valid.sum().item()),
                        )
                    )
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    doc = dict(
        rows=rows,
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
        scope="CSA indexer from prepared QR, weights and compressed_kv_score",
    )
    if action == "measure":
        doc["lock_sha256"] = sha(lock)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("probe", "measure"))
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    with torch.inference_mode():
        persist(a.out, collect(a.action))
