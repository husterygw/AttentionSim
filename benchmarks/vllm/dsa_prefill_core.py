"""Detach the prepared BF16 core at the entry actually consumed by V3.2."""

from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import vllm.model_executor.layers.attention.sparse_mla_attention as sparse_layer
import vllm.v1.attention.backends.mla.flashmla_sparse as flashmla
import vllm.vllm_flash_attn as flash_attn
from benchmarks.vllm import dsa_module as module

EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "data/raw/b200/dsa/prefill_index_selection.npz"
)


def record(stack, obj, name, store, key):
    original = getattr(obj, name)

    def wrapped(*args, **kwargs):
        store[key] = partial(original, *args, **kwargs)
        return original(*args, **kwargs)

    stack.enter_context(patch.object(obj, name, wrapped))


def sample(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(4):
            fn()
    for _ in range(3):
        graph.replay()
    times = []
    for _ in range(7):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 250)
    return times


class Core:
    def __init__(self, prompt, *, probe_route=None, ids=None, archived=False):
        self.prompt = prompt
        self.route = route = probe_route or prompt.main_route
        self.b, self.n = prompt.b, prompt.n
        op = prompt.op
        self.impl = op.impl
        self.scale = self.impl.scale
        self.cache = op.kv_cache
        self.table = prompt.table
        self.ids = prompt.out
        self.impl.prepare_for_batch(prompt.main)
        recorded = {}
        if probe_route is None:
            with ExitStack() as st:
                if route == "sparse_mqa":
                    record(st, self.impl, "forward_mqa", recorded, "core")
                elif route == "dense_mha":
                    record(
                        st,
                        prompt.main.prefill.prefill_backend,
                        "run_prefill_new_tokens",
                        recorded,
                        "core",
                    )
                else:
                    record(st, self.impl, "_run_masked_mha", recorded, "core")
                prompt.forward()
            worker = recorded["core"]
            if route == "sparse_mqa":
                q = worker.args[0]
                self.q = torch.cat(q, -1) if isinstance(q, tuple) else q
            else:
                self.expanded = worker
                self.q, self.k, self.v = (
                    worker.keywords[name] for name in ("q", "k", "v")
                )
            if archived:
                with np.load(EXAMPLE, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(
                        prompt.table.cpu().numpy(), saved["page_table"]
                    )
                    self.ids.copy_(torch.from_numpy(saved["ids"]).to(self.ids))
        else:
            tokens = self.b * self.n
            opts = module.OPTS
            self.ids.copy_(torch.as_tensor(ids, device="cuda"))
            if route == "sparse_mqa":
                self.q = torch.randn(tokens, 128, 576, **opts)
                self.cache.normal_()
            elif route == "masked_mha":
                self.q = torch.randn(tokens, 128, 192, **opts)
                self.k = torch.randn_like(self.q)
                self.v = torch.randn(tokens, 128, 256, **opts)[..., 128:]
                starts = (
                    torch.arange(self.b + 1, device="cuda", dtype=torch.int32) * self.n
                )
                self.expanded = partial(
                    self.impl._run_masked_mha,
                    q=self.q,
                    k=self.k,
                    v=self.v,
                    cu_seqlens_q=starts,
                    cu_seqlens_k=starts,
                    max_seqlen_q=self.n,
                    max_seqlen_k=self.n,
                    topk_per_req=list(self.ids.split(self.n)),
                    q_lens=[self.n] * self.b,
                    causal=True,
                    topk_mask_workspace=prompt.main.prefill.topk_mask_workspace
                    if prompt.main.prefill
                    else None,
                )
            else:
                raise ValueError(route)

    def run(self):
        if self.route == "sparse_mqa":
            self.impl.record_logical_topk_ready()
            return self.impl.forward_mqa(
                self.q, self.cache, self.prompt.main, self.prompt.op
            )[0]
        return self.expanded()

    def stages(self):
        calls = {}
        with ExitStack() as st:
            if self.route == "sparse_mqa":
                # Retain the event and both streams inside the mapping microbenchmark.
                decode = self.prompt.main.num_decode_tokens == self.b * self.n
                if decode:
                    record(
                        st,
                        self.impl,
                        "_convert_logical_to_physical_topk",
                        calls,
                        "mapping",
                    )
                else:
                    record(
                        st,
                        flashmla,
                        "triton_convert_req_index_to_global_index",
                        calls,
                        "mapping",
                    )
                record(st, self.impl, "_bf16_flash_mla_kernel", calls, "attention")
            elif self.route == "masked_mha":
                record(st, sparse_layer, "_build_topk_mask", calls, "mask")
                record(st, flash_attn, "flash_attn_varlen_func", calls, "attention")
            else:
                return {"attention": self.run}
            self.run()
        if self.route == "sparse_mqa" and decode:
            mapping = calls["mapping"]

            def ready_map():
                self.impl.record_logical_topk_ready()
                return mapping()

            calls["mapping"] = ready_map
        return calls

    def verify(self):
        output = self.run()
        width = 512 if self.route == "sparse_mqa" else 128
        assert list(output.shape) == [self.b * self.n, 128, width]
        worst = 0.0
        checked = 0
        for request in sorted({0, self.b - 1}):
            for t in (
                range(self.n)
                if self.b * self.n <= 32
                else sorted(
                    {
                        0,
                        self.n // 2,
                        self.n - 1,
                        min(self.n - 1, 2047),
                        min(self.n - 1, 2048),
                    }
                )
            ):
                row = request * self.n + t
                if self.route == "dense_mha":
                    ids = torch.arange(t + 1, device="cuda")
                else:
                    ids = self.ids[row]
                    ids = ids[ids >= 0].long()
                    assert (
                        ids.numel() == min(t + 1, 2048)
                        and (ids <= t).all()
                        and ids.unique().numel() == ids.numel()
                    )
                heads = [0, 63, 127]
                q = self.q[row, heads].double()
                if self.route == "sparse_mqa":
                    kv = self.cache.view(-1, 576)[
                        self.table[request, ids // 64].long() * 64 + ids % 64
                    ].double()
                    ref = (q @ kv.T * self.scale).softmax(-1) @ kv[:, :512]
                else:
                    ix = request * self.n + ids
                    keys = self.k[ix[:, None], heads].double()
                    values = self.v[ix[:, None], heads].double()
                    prob = (
                        torch.einsum("hd,thd->ht", q, keys).mul(self.scale).softmax(-1)
                    )
                    ref = torch.einsum("ht,thd->hd", prob, values)
                torch.testing.assert_close(
                    output[row, heads].double(), ref, rtol=0.04, atol=0.012
                )
                worst = max(
                    worst, (output[row, heads].double() - ref).abs().max().item()
                )
                checked += 1
        return dict(rows=checked, heads_per_row=3, max_abs=worst)
