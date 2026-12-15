"""Profile B200 V4.1 bounded SWA replay under native PIECEWISE graphs."""

from pathlib import Path

from harness.collect.worker_attention import batch, engine
from microbench.v41_worker_module import case

SIZES = [
    1,
    2,
    4,
    8,
    64,
    128,
    160,
    192,
    256,
    384,
    512,
    640,
    736,
    768,
    800,
    896,
    1024,
    1280,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
]


def panel():
    rows = [
        ([n], 0)
        for n in (
            76,
            115,
            150,
            189,
            235,
            369,
            490,
            610,
            720,
            751,
            795,
            870,
            1000,
            1260,
            1500,
            2010,
            2900,
            4000,
            6030,
            8030,
        )
    ]
    rows += [
        ([n] * b, 0)
        for n, b in (
            (100, 2),
            (108, 4),
            (98, 8),
            (310, 2),
            (390, 2),
            (306, 4),
            (209, 8),
            (975, 4),
            (502, 8),
            (779, 8),
            (983, 8),
        )
    ]
    rows += [
        ([n], h)
        for n, h in (
            (1264, 1024),
            (2050, 1792),
            (4097, 3840),
            (8130, 7808),
            (3270, 2048),
            (4200, 2048),
            (7680, 4096),
            (8110, 2048),
        )
    ]
    return rows


def collect(mode, path, frozen=None):
    import random
    import torch
    import vllm
    from attention_sim.hardware.loader import digest
    from harness.native import persist

    if (mode == "holdout" and frozen is None) or (mode == "smoke" and frozen is not None):
        raise ValueError("holdout requires a forecast, smoke does not accept one")
    cfg = dict(case((2,) * 8), phase="chunk")
    work = path.parent
    work.mkdir(exist_ok=True, parents=True)
    wanted = [([128], 0), ([768], 0), ([1024], 512), ([4096], 2048), ([8192], 0)]
    if mode == "probe":
        wanted = panel()
    if frozen:
        wanted = [(r["lengths"], r["hit"]) for r in frozen["rows"]]
    else:
        random.Random(817).shuffle(wanted)
    rows = []
    with engine(
        cfg,
        [cfg],
        work,
        True,
        graph_sizes=SIZES,
        max_batch_tokens=8192,
        worker_extension_cls="benchmarks.vllm.v41_replay.ReplayAudit",
        kv_cache_bytes=12 << 30,
    ) as llm:
        (config,) = llm.collective_rpc("setup_replay")
        print("CFG", config, flush=True)
        llm.collective_rpc("finite_weights")
        for lengths, h in wanted:
            llm.reset_prefix_cache()
            prompts = [[3 + (j + i * 41) % 1000 for j in range(n)] for i, n in enumerate(lengths)]
            if h:
                batch(llm, [dict(prompt_token_ids=t[:h]) for t in prompts], 1)
                llm.collective_rpc("inspect_replay")
            batch(llm, [dict(prompt_token_ids=t) for t in prompts], 1)
            (steps,) = llm.collective_rpc("inspect_replay", args=("probe" if mode == "smoke" else mode,))
            row = steps[-1]
            print(
                "NATIVE",
                lengths,
                h,
                row["past"],
                row["query"],
                row["padded"],
                row["graph"],
                row.get("evidence"),
                flush=True,
            )
            rows.append(dict(lengths=lengths, hit=h, steps=steps))
    body = dict(
        protocol="v41_replay_" + mode,
        config=config,
        rows=rows,
        vllm=vllm.__version__,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        scratch="zero_before_warmup",
        rope_positions=32768,
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
        frozen_id=frozen["id"] if frozen else None,
    )
    persist(path, dict(body, id=digest(body)))


if __name__ == "__main__":
    import argparse
    from harness.validation.mla_eval import verified

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["smoke", "probe", "holdout"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--frozen", type=Path)
    a = ap.parse_args()
    collect(a.mode, a.out, verified(a.frozen) if a.frozen else None)
