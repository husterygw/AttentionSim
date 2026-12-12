"""B200 RM19 worker holdout, with observed non-speculative state slots."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from attention_sim.hardware.loader import read_profile
from harness.collect.worker_attention import AttentionTraceWorkerExtension, batch, engine, inspect_trace
from harness.native import persist

BATCHES = (
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    12,
    15,
    16,
    17,
    20,
    21,
    22,
    24,
    25,
    28,
    31,
    32,
    33,
    40,
    41,
    48,
    49,
    56,
    57,
    63,
    64,
)


class RecurrentObserver(AttentionTraceWorkerExtension):
    def observe_recurrence(self):
        import torch

        if not self.use_v2_model_runner:
            raise ValueError("V2 runner required")
        runner = self.model_runner
        layers = runner.vllm_config.compilation_config.static_forward_context
        (name,) = self.get_kv_cache_spec()
        conv, state, *_ = layers[name].kv_cache
        if state.dtype != torch.float32 or conv.dtype != torch.bfloat16:
            raise ValueError("unexpected recurrent buffer precision")
        prepare = runner.prepare_attn

        def observe(inputs):
            tables, mappings = prepare(inputs)
            if not inputs.has_prefill and inputs.num_reqs:
                n = inputs.num_tokens_after_padding
                self._rm19_table = tables[0][:n, 0]
            return tables, mappings

        runner.prepare_attn = observe
        return dict(
            runner="V2",
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            layout=[
                dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype)) for t in (conv, state)
            ],
            specs=self.attention_sim_cache_specs(),
        )

    def rm19_slots(self):
        # Copy after the profiled decode step, never inside its timing interval.
        return self._rm19_table.tolist()


def collect(family, confirm):
    from harness.validation.recurrent_panel import lock, WORKER

    forecast_id = lock(family, True) if confirm else None
    profile = read_profile("recurrent_resource.json")
    cases = [
        dict(kind=family, b=b, p=96 if confirm else 32, q=1, phase="decode")
        for b in (WORKER if confirm else BATCHES)
    ]
    rows = []
    with TemporaryDirectory() as folder:
        path = Path(folder)
        with engine(
            cases[0], cases, path, worker_extension_cls="microbench.recurrent_worker.RecurrentObserver"
        ) as llm:
            (meta,) = llm.collective_rpc("observe_recurrence")
            for case in cases:
                b = case["b"]
                prompts = [
                    dict(prompt_token_ids=[2 + (j + 37 * i) % 1000 for j in range(case["p"])])
                    for i in range(b)
                ]
                batch(llm, prompts, 2)
                samples = []
                signature = None
                for _ in range(5):
                    llm.start_profile()
                    try:
                        batch(llm, prompts, 2)
                    finally:
                        llm.stop_profile()
                    (slots,) = llm.collective_rpc("rm19_slots")
                    if len(set(slots[:b])) != b or min(slots[:b]) <= 0 or any(slots[b:]):
                        raise ValueError(f"unexpected block table: {slots}")
                    (trace,) = path.rglob("*.pt.trace.json.gz")
                    result = inspect_trace(trace, case)
                    trace.unlink()
                    (stage,) = result["core"]["timeline"]
                    identity = dict(kernel=stage["kernel"], launch=stage["launch"])
                    if signature and signature != identity:
                        raise ValueError("dispatch changed during sampling")
                    signature = identity
                    samples.append(stage["duration_us"])
                rows.append(dict(batch=b, past=case["p"], slots=slots, samples_us=samples, **signature))
                print("verified", family, b, flush=True)
    return dict(
        family=family, forecast_id=forecast_id, profile_id=profile["id"], vllm="0.32.0", **meta, rows=rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["kda", "gdn"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    persist(args.out, collect(args.family, args.confirm))
