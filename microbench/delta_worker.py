"""Observe real vLLM TP1 layer timelines, with and without a pre-submission barrier."""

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


class ModuleObserver(AttentionTraceWorkerExtension):
    def module_watch(self, f):
        import torch

        runner = self.model_runner
        if not self.use_v2_model_runner:
            raise ValueError("V2 required")
        (name,) = self.get_kv_cache_spec()
        layer = runner.vllm_config.compilation_config.static_forward_context[name]
        roles = (
            ("in_proj_qkvgfab", "f_b_proj", "o_proj")
            if f == "kda"
            else ("in_proj_qkvz", "in_proj_ba", "out_proj")
        )
        weights = [getattr(layer, r).weight for r in roles]
        if not all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in weights):
            raise ValueError("unexpected weights")
        state = runner.model_state
        prepare = state.prepare_attn
        self._queue = False
        self._steps = []

        def watch(inputs, mode, *args, **kw):
            result = prepare(inputs, mode, *args, **kw)
            self._steps.append((inputs.num_tokens_after_padding, mode.name))
            # Delay GPU work BEFORE the layer only. No change inside the model.
            if self._queue and inputs.has_prefill:
                torch.cuda._sleep(12_000_000)
            return result

        state.prepare_attn = watch
        return dict(
            weights=[list(t.shape) for t in weights],
            cache=self.attention_sim_cache_specs(),
            overlap=getattr(layer, "_projection_overlap_max_tokens", 0),
            fused_spec=getattr(layer, "enable_fused_gdn_spec_decode", False),
            uuid=str(torch.cuda.get_device_properties(0).uuid),
        )

    def module_steps(self, queue=False):
        steps, self._steps = self._steps, []
        self._queue = queue
        return steps


def extract(path, phase, b, q, modes):
    _, steps, parts = gpu_events(path)
    out = []
    records = list(zip(steps, parts, modes, strict=True))
    for (schedule, _, _), (events, graphs), (m, mode) in records[-1:] if phase == "decode" else records:
        if phase == "decode":
            if schedule != (0, 0, b, b):
                raise ValueError(schedule)
            tokens = 1
        else:
            if schedule[0] != b or schedule[1] % b or any(schedule[2:]):
                raise ValueError(schedule)
            tokens = schedule[1] // b
        # The one-layer model has three attention and two MLP matmuls.
        mm = [i for i, e in enumerate(events) if e["name"].startswith(("nvjet_", "void cutlass::Kernel"))]
        if len(mm) != 5:
            raise ValueError([e["name"][:82] for e in events])
        end = mm[2] + 1
        if "splitKreduce" in events[end]["name"]:
            end += 1
        start = events[mm[0]]["ts"]
        layer = []
        for e in events[mm[0] : end]:
            layer.append(
                dict(
                    name=e["name"][:160],
                    start=round(e["ts"] - start, 4),
                    us=e["dur"],
                    stream=e["args"]["stream"],
                    **launch_geometry(e),
                )
            )
        out.append(dict(tokens=tokens, m=m, mode=mode, graphs=graphs, events=layer))
    if sum(s["tokens"] for s in out) != q:
        raise ValueError("unexpected prefix reuse")
    return out


def additional_panel(phase):
    if phase == "decode":
        return [(b, 80, 1) for b in (1, 3, 8, 13, 27, 35, 57, 64)]
    return [
        (b, 256 if phase == "chunk" else 0, q)
        for b,q in ((1,11),(1,84),(1,385),(1,1300),(2,79),(3,192),(4,321),(8,600))
    ]


def collect(f, phase, confirm, *, additional=False):
    if confirm:
        from harness.validation.delta_module import panel, prediction
        from harness.validation.evidence import forecast_digest

        shapes = additional_panel(phase) if additional else panel(phase)
        lock = forecast_digest([(s, prediction(f, phase, *s)) for s in shapes], None)
    else:
        lock = None
        shapes = (
            [(b, 32, 1) for b in (1, 3, 6, 16, 24, 35, 48, 64)]
            if phase == "decode"
            else [
                (b, 128 if phase == "chunk" else 0, q)
                for b, q in [(1, 5), (1, 65), (1, 127), (1, 512), (2, 97), (3, 390), (6, 768), (8, 976)]
            ]
        )
    cases = [dict(kind=f, phase=phase, b=b, p=p, q=q) for b, p, q in shapes]
    rows = []
    with TemporaryDirectory() as folder:
        path = Path(folder)
        with engine(
            cases[0],
            cases,
            path,
            kv_cache_bytes=4 << 30,
            max_batch_tokens=8192,
            worker_extension_cls="microbench.delta_worker.ModuleObserver",
        ) as llm:
            (meta,) = llm.collective_rpc("module_watch", args=(f,))
            print("META", meta, flush=True)
            for b, p, q in shapes:
                decode = phase == "decode"
                prompts = [
                    dict(prompt_token_ids=[2 + (j + 37 * i) % 1000 for j in range(p if decode else p + q)])
                    for i in range(b)
                ]
                samples = []
                control = []
                repeat = 5 if confirm else 2
                for rep in range(-1, repeat * (1 if decode else 2)):
                    if phase == "chunk":
                        llm.reset_prefix_cache()
                        batch(
                            llm,
                            [dict(prompt_token_ids=x["prompt_token_ids"][:p] + [1005]) for x in prompts],
                            1,
                        )
                    queue = not decode and rep % 2 == 1 and rep >= 0
                    llm.collective_rpc("module_steps", args=(queue,))
                    if rep >= 0:
                        llm.start_profile()
                    batch(llm, prompts, 2 if decode else 1)
                    if rep >= 0:
                        llm.stop_profile()
                        (modes,) = llm.collective_rpc("module_steps")
                        (file,) = path.rglob("*.pt.trace.json.gz")
                        (samples if decode or queue else control).append(extract(file, phase, b, q, modes))
                        file.unlink()
                rows.append(dict(b=b, p=p, q=q, control=control, samples=samples))
                print("OK", b, p, q, [(s["m"], s["mode"], s["graphs"]) for s in samples[0]], flush=True)
    return dict(
        family=f, phase=phase, device="b200", vllm="0.32.0", budget=8192, forecast=lock, meta=meta, rows=rows
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=["kda", "gdn"])
    cli.add_argument("phase", choices=["decode", "prefill", "chunk"])
    cli.add_argument("out", type=Path)
    cli.add_argument("--confirm", action="store_true")
    cli.add_argument("--additional", action="store_true")
    a = cli.parse_args()
    data = collect(a.family, a.phase, a.confirm or a.additional, additional=a.additional)
    with gzip.open(a.out, "xt") as file:
        json.dump(data, file, allow_nan=False, separators=(",", ":"))
