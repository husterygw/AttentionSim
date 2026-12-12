"""Collect paired FULL verification rounds from unmodified V2 ngram scheduling."""

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from harness.collect.worker_attention import (
    AttentionTraceWorkerExtension,
    engine,
    batch,
    gpu_events,
    launch_geometry,
)
from harness.validation.speculative import panel, forecast, QUERIES


class Observer(AttentionTraceWorkerExtension):
    def watch(self, f):
        r = self.model_runner
        if not self.use_v2_model_runner:
            raise ValueError("V2 required")
        s = r.model_state
        prepare = s.prepare_attn
        self._steps = []

        def wrapped(x, mode, *args, **kw):
            ret = prepare(x, mode, *args, **kw)
            a = next(iter(ret.values()))
            if a.num_spec_decodes:
                self._steps.append(
                    dict(
                        mode=mode.name,
                        m=x.num_tokens_after_padding,
                        gb=x.num_reqs_after_padding,
                        requests=list(x.req_ids),
                        previous=a.num_accepted_tokens.clone(),
                        slots=a.spec_state_indices_tensor.clone(),
                        cu=a.spec_query_start_loc.clone(),
                    )
                )
            else:
                self._steps.append(None)
            return ret

        s.prepare_attn = wrapped
        (name,) = self.get_kv_cache_spec()
        layer = r.vllm_config.compilation_config.static_forward_context[name]
        import torch

        weights = (
            ("in_proj_qkvgfab", "f_b_proj", "o_proj")
            if f == "kda"
            else ("in_proj_qkvz", "in_proj_ba", "out_proj")
        )
        if not all(getattr(layer, w).weight.dtype == torch.bfloat16 for w in weights):
            raise ValueError("requires BF16")
        return dict(
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            cache=self.attention_sim_cache_specs(),
            layout=[[list(t.shape[1:]), list(t.stride())] for t in layer.kv_cache],
            recovery=getattr(layer, "use_recoverssm", False),
            weights=[list(getattr(layer, w).weight.shape) for w in weights],
        )

    def read(self):
        steps, self._steps = self._steps, []
        return [
            None if s is None else {k: t.tolist() if hasattr(t, "tolist") else t for k, t in s.items()}
            for s in steps
        ]


def extract(path, meta, b, q):
    _, steps, parts = gpu_events(path)
    evidence = []
    ids = None
    for (shape, _, _), (events, graphs), a in zip(steps, parts, meta, strict=True):
        if a is None:
            continue
        if ids is None:
            ids = a["requests"]
        if shape != (0, 0, b, b * q) or a["mode"] != "FULL" or graphs != 1 or a.pop("requests") != ids:
            raise ValueError((shape, graphs, a))
        mm = [i for i, e in enumerate(events) if e["name"].startswith(("nvjet_", "void cutlass::Kernel"))]
        if len(mm) < 3:
            raise ValueError("missing projection")
        end = mm[2] + 1
        if end < len(events) and "splitKreduce" in events[end]["name"]:
            end += 1
        start = events[mm[0]]["ts"]
        layer = [
            dict(
                name=e["name"][:165],
                us=e["dur"],
                start=round(e["ts"] - start, 4),
                stream=e["args"]["stream"],
                **launch_geometry(e),
            )
            for e in events[mm[0] : end]
        ]
        evidence.append(dict(**a, events=layer, graphs=graphs))
        if len(evidence) == 2:
            return evidence
    raise ValueError("missing consecutive verify steps")


def constrained(llm, prompts, q):
    # A fixed allowed token and a prior mismatch exercise both acceptance
    # extremes without changing the model, kernels or attention metadata.
    from vllm import SamplingParams

    params = SamplingParams(
        allowed_token_ids=[500], temperature=0, max_tokens=q + 3, ignore_eos=True, detokenize=False
    )
    core = llm.llm_engine.engine_core
    core.call_utility("pause_scheduler", "keep", False)
    try:
        llm.enqueue(prompts, params, use_tqdm=False)
    finally:
        core.call_utility("resume_scheduler")
    outputs = llm.wait_for_completion(use_tqdm=False)
    if len(outputs) != len(prompts) or any(set(o.outputs[0].token_ids) != {500} for o in outputs):
        raise ValueError("expected constrained sampling")


def collect(f, q, controls):
    lock = forecast(f, q)
    c = dict(kind=f, phase="decode", draft_tokens=q - 1, b=64, q=q, p=128)
    rows = []
    with (
        TemporaryDirectory() as td,
        engine(
            c,
            [c],
            Path(td),
            worker_extension_cls="microbench.speculative_worker.Observer",
            kv_cache_bytes=8 << 30,
            max_batch_tokens=8192,
        ) as llm,
    ):
        (meta,) = llm.collective_rpc("watch", args=(f,))
        for b, p in [(3, 128), (8, 128), (16, 128)] if controls else panel():
            prompts = [dict(prompt_token_ids=[(j + 37 * i) % 1024 for j in range(p)]) for i in range(b)]
            if controls:
                prompts = [
                    dict(prompt_token_ids=([500, 501] if i % 2 else [501, 501]) + [502] * (p - 2))
                    for i in range(b)
                ]
            samples = []
            for rep in range(-1, 5):
                if rep >= 0:
                    llm.start_profile()
                if controls:
                    constrained(llm, prompts, q)
                else:
                    batch(llm, prompts, q + 3)
                if rep >= 0:
                    llm.stop_profile()
                (steps,) = llm.collective_rpc("read")
                if rep >= 0:
                    (path,) = Path(td).rglob("*.pt.trace.json.gz")
                    samples.append(extract(path, steps, b, q))
                    path.unlink()
            rows.append(dict(b=b, p=p, samples=samples))
            print("OK", f, q, b, p, flush=True)
    return dict(family=f, q=q, device="b200", vllm="0.32.0", meta=meta, forecast=lock, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=["kda", "gdn"])
    cli.add_argument("q", type=int, choices=QUERIES)
    cli.add_argument("out", type=Path)
    cli.add_argument("--controls", action="store_true")
    args = cli.parse_args()
    data = collect(args.family, args.q, args.controls)
    with gzip.open(args.out, "xt") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))
