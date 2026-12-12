"""Trace one local vLLM prefill cohort. Prefix priming is outside all measurements."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from harness.collect.worker_attention import (
    AttentionTraceWorkerExtension,
    engine,
    batch,
    gpu_events,
    launch_geometry,
)
from harness.native import persist


class ChunkObserver(AttentionTraceWorkerExtension):
    def rm20_watch(self):
        if not self.use_v2_model_runner:
            raise RuntimeError("expected V2")
        runner = self.model_runner
        (name,) = self.get_kv_cache_spec()
        layer = runner.vllm_config.compilation_config.static_forward_context[name]
        conv, state, *_ = layer.kv_cache
        self._rm20 = []
        exporter = getattr(layer, "_checkpoint_exporter", None)
        if exporter:
            export = exporter.export

            def checked_export(checkpoint, **kw):
                x = kw["raw_qkv"]
                # Host arithmetic guard before launching vLLM's int32 gather.
                address = (x.size(0) - 1) * x.stride(0) + x.size(1) - 1
                if address >= 2**31:
                    raise ValueError("checkpoint raw QKV indexing exceeds signed int32")
                self._rm20.append((x.stride(0), checkpoint.offsets, checkpoint.state_indices.clone()))
                export(checkpoint, **kw)

            from types import SimpleNamespace

            layer._checkpoint_exporter = SimpleNamespace(export=checked_export)
        return dict(
            runner="V2",
            cache=self.attention_sim_cache_specs(),
            state_shape=list(state.shape),
            state_stride=list(state.stride()),
            conv_shape=list(conv.shape),
            precision=[str(conv.dtype), str(state.dtype)],
        )

    def rm20_exports(self):
        events = [dict(stride=s, offsets=o, slots=i.tolist()) for s, o, i in self._rm20]
        self._rm20.clear()
        return events


def inspect(path, b, q):
    from benchmarks.vllm.chunk_resource import stage

    _, steps, parts = gpu_events(path)
    result = []
    for (schedule, _, _), (events, graphs) in zip(steps, parts, strict=True):
        if schedule[0] != b or schedule[1] % b or any(schedule[2:]):
            raise ValueError(f"unexpected schedule {schedule}")
        launches = []
        for e in events:
            key = stage(e["name"])
            if "triton_" in e["name"] and "rsqrt_silu" in e["name"]:
                key = "output_gate"
            if key:
                launches.append(dict(stage=key, us=e["dur"], **launch_geometry(e)))
        if not launches:
            raise ValueError("missing native core")
        result.append(dict(tokens=schedule[1] // b, graphs=graphs, launches=launches))
    if sum(x["tokens"] for x in result) != q:
        raise ValueError("prefix cache did not reuse the intended history")
    return result


def panel(f, phase, confirm):
    if phase == "long":
        return [(8, 6144, 384)]
    if confirm:
        from harness.validation.chunk_score import worker_shapes

        return worker_shapes(f, phase)
    return [
        (b, 128 if phase == "chunk" else 0, q)
        for b, q in [
            (1, 15),
            (1, 64),
            (1, 65),
            (1, 128),
            (1, 384),
            (1, 512),
            (1, 1024),
            (1, 2048),
            (2, 16),
            (2, 63),
            (2, 127),
            (2, 256),
            (3, 65),
            (4, 384),
            (5, 128),
            (8, 512),
            (8, 1024),
        ]
    ]


def collect(f, phase, confirm):
    cases = [
        dict(b=b, p=p, q=q, kind=f, phase="chunk" if p else "prefill") for b, p, q in panel(f, phase, confirm)
    ]
    lock = None
    if confirm:
        from harness.validation.chunk_score import forecast

        lock = forecast(f, phase)
    rows = []
    with TemporaryDirectory() as tmp:
        trace = Path(tmp)
        with engine(
            cases[0],
            cases,
            trace,
            kv_cache_bytes=4 << 30,
            max_batch_tokens=8192,
            worker_extension_cls="microbench.chunk_worker.ChunkObserver",
        ) as llm:
            (meta,) = llm.collective_rpc("rm20_watch")
            for case in cases:
                b, p, q = [case[k] for k in ("b", "p", "q")]
                prompts = [
                    {"prompt_token_ids": [2 + (j + 37 * i) % 1000 for j in range(p + q)]} for i in range(b)
                ]
                samples = []
                for rep in range(-1, 5 if confirm else 3):
                    if p:
                        llm.reset_prefix_cache()
                        batch(
                            llm,
                            [{"prompt_token_ids": x["prompt_token_ids"][:p] + [1005]} for x in prompts],
                            1,
                        )
                        llm.collective_rpc("rm20_exports")
                    if rep >= 0:
                        llm.start_profile()
                    batch(llm, prompts, 1)
                    if rep >= 0:
                        llm.stop_profile()
                        (path,) = trace.rglob("*.pt.trace.json.gz")
                        observed = inspect(path, b, q)
                        path.unlink()
                        (exports,) = llm.collective_rpc("rm20_exports")
                        for export in exports:
                            slots = export["slots"]
                            if len(set(slots)) != b or min(slots) < 1 or max(slots) >= meta["state_shape"][0]:
                                raise ValueError("invalid checkpoint slots")
                        samples.append(dict(steps=observed, exports=exports))
                rows.append(dict(b=b, p=p, q=q, samples=samples))
                print(
                    "OK",
                    f,
                    b,
                    p,
                    q,
                    [([e["stage"] for e in s["launches"]], s["tokens"]) for s in observed],
                    flush=True,
                )
    return dict(
        family=f, phase=phase, forecast=lock, meta=meta, rows=rows, device="b200", vllm="0.32.0", budget=8192
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("family", choices=["kda", "gdn"])
    cli.add_argument("phase", choices=["prefill", "chunk", "long"])
    cli.add_argument("output", type=Path)
    cli.add_argument("--confirm", action="store_true")
    a = cli.parse_args()
    persist(a.output, collect(a.family, a.phase, a.confirm))
