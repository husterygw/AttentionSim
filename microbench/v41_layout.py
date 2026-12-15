"""Fixed worker configuration for comparable native B200 V4.1 measurements."""

import argparse
import gzip
import json
from pathlib import Path

from attention_sim.hardware.loader import digest
from harness.collect.worker_attention import batch, engine
from harness.validation.mla_eval import verified
from microbench.v41_worker_module import case, prompts

BUDGET = 40960
ORDERS = ((27607, 31120, 32000, BUDGET), (BUDGET, 32000, 31120, 27607), (32000, 27607, BUDGET, 31120))
EXTENSION = "benchmarks.vllm.v41_layout.LayoutAudit"


def save(path, body):
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(dict(body, id=digest(body)), separators=(",", ":"), allow_nan=False).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(raw, mtime=0))


def check_config(info, tokens):
    if any(
        info[k] != v
        for k, v in {
            "tokens": tokens,
            "seqs": 32,
            "context": 24576,
            "tp": 1,
            "cache": 12 << 30,
            "vllm": "0.32.0",
        }.items()
    ):
        raise ValueError(f"unexpected worker config {info}")


def collect(rows, folder, tokens, lock_id, trial=None, probe=False):
    if max(len(r["past"]) * (max(r["past"]) + 1) for r in rows) > tokens:
        raise ValueError("panel exceeds fixed token budget")
    folder.mkdir(exist_ok=True, parents=True)
    config = [case(r["past"]) for r in rows]
    results = []
    with engine(
        config[0],
        [case([2] * 32), *config],
        folder,
        True,
        worker_extension_cls=EXTENSION,
        kv_cache_bytes=12 << 30,
        max_batch_tokens=tokens,
    ) as llm:
        (batches,) = llm.collective_rpc("attention_sim_v41_decode_setup")
        (cfg,) = llm.collective_rpc("attention_sim_v41_module_config")
        (uid,) = llm.collective_rpc("attention_sim_wave_device")
        (info,) = llm.collective_rpc("attention_sim_layout_config")
        check_config(info, tokens)
        print("worker", trial, uid, info, flush=True)
        llm.collective_rpc("attention_sim_v41_test_weights")
        for j, r in enumerate(rows):
            past = r["past"]
            batch(llm, prompts(past), 2)
            if probe:
                (data,) = llm.collective_rpc(
                    "attention_sim_v41_module", args=(r["roles"],), kwargs={"probe": True}
                )
            else:
                trace = (trial is not None and past[0] == 246) or (
                    trial is None
                    and past[0] in (338, 694)
                    and len(past) in (1, 2, 8, 9, 15, 16, 23, 24, 31, 32)
                )
                (data,) = llm.collective_rpc("attention_sim_layout", args=(r["roles"], trace))
            if any(sorted(x["past"]) != sorted(past) for x in data.values()):
                raise ValueError("worker rescheduled requests")
            results.append({"past": past, "roles": r["roles"], "native": data})
            print(trial, tokens, j + 1, len(rows), len(past), max(past), flush=True)
    return {
        "protocol": "v41_module_probe" if probe else "v41_module_holdout",
        "device": "NVIDIA B200",
        "uuid": uid,
        "worker": info,
        "trial": trial,
        "vllm": info["vllm"],
        "config": cfg,
        "graph_batches": batches,
        "rows": results,
        "frozen_id": lock_id,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frozen",type=Path,required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--stages", type=Path, help="also measure detached phases for the independent cohort")
    a = parser.parse_args()
    lock = verified(a.frozen)
    if a.stages and a.probe:
        parser.error("choose either a probe or combined validation")
    if lock["tokens"] != BUDGET:
        raise ValueError("incompatible frozen budget")
    subset = lock["panels"]["independent"]["rows"]
    rows = subset if a.probe else lock["rows"]
    save(a.out, collect(rows, a.out.with_suffix(".work"), BUDGET, lock["id"], probe=a.probe))
    if a.stages:
        save(a.stages, collect(subset, a.stages.with_suffix(".work"), BUDGET, lock["id"], probe=True))


if __name__ == "__main__":
    main()
