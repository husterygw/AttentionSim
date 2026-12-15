"""Freeze prefill predictions before collecting independent attention timings."""

import argparse
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v41 import replay as model
from attention_sim.hardware.resource import load_resource
from harness.calibration.v41_replay import build, spec, topology
from harness.native import persist, sha
from harness.validation.evidence import matches_source
from harness.validation.dsa_resource import percentiles
from harness.validation.mla_eval import verified
from harness.validation.worker_paged_decode import compare, direction_summary


def panel():
    cases = [
        ([q], 0)
        for q in (
            64,
            127,
            128,
            129,
            256,
            512,
            736,
            737,
            767,
            768,
            769,
            1024,
            1536,
            2048,
            3072,
            4096,
            6144,
            8192,
        )
    ]
    cases += [([q] * b, 0) for b in (2, 4, 8) for q in (96, 128, 192, 256, 512, 1024)]
    cases += [
        (lengths, 0)
        for lengths in (
            [64, 129],
            [97, 665],
            [80, 128, 176, 256],
            [64, 129, 257, 513],
            [128, 256, 512, 1024],
            [80, 96, 127, 128, 129, 160, 192, 256],
        )
    ]
    cases += [([q], h) for q in (1024, 2048, 4096, 8192) for h in (128, q // 2, q - 256, q - 128)]
    cases += [([q] * b, h) for b, q, h in ((2, 1024, 512), (4, 1024, 768), (8, 512, 256), (4, 512, 384))]
    cases += [([1024, 1152, 1280, 1536], 512), ([768, 896], 512), ([320], 256)]
    cases += [([8192 + q], 0) for q in (64, 128, 256, 512, 768, 1024, 1536, 2048, 4096)]
    random.Random(4132).shuffle(cases)
    return cases


def sources():
    root = Path(__file__).resolve().parents[2]
    return {
        "worker": sha(root / "harness/collect/worker_attention.py"),
        "weights": sha(root / "benchmarks/vllm/v41_worker_module.py"),
    } | {
        d: sha(root / d / filename)
        for d, filename in (
            ("attention_sim/paths/deepseek_v41", "replay.py"),
            ("benchmarks/vllm", "v41_replay.py"),
            ("harness/calibration", "v41_replay.py"),
            ("harness/validation", "v41_replay.py"),
            ("microbench", "v41_replay.py"),
        )
    }


def freeze(probes):
    hw = load_resource()
    profile = build(probes)
    seen = {(tuple(r["lengths"]), r["hit"]) for r in probes["rows"]}
    rows = []
    for lengths, hit in panel():
        key = tuple(lengths), hit
        if key in seen:
            raise ValueError("reused calibration or holdout shape")
        seen.add(key)
        r = model.requests(spec(lengths, hit))
        forecast = model.estimate(r, profile, hw, trace=True)
        rows.append(dict(lengths=lengths, hit=hit, forecast=forecast))
    environment = {key: probes[key] for key in ("gpu_uuid", "cuda", "torch", "scratch", "rope_positions")}
    body = dict(
        rows=rows, profile=profile, config=probes["config"], sources=sources(), environment=environment
    )
    return dict(body, id=digest(body))


def score(f, raw):
    if (
        raw["protocol"] != "v41_replay_holdout"
        or f["id"] != raw["frozen_id"]
        or raw["config"] != f["config"]
        or not matches_source(f, sources())
        or any(raw[key] != v for key, v in f["environment"].items())
        or raw["device"] != "NVIDIA B200"
        or raw["vllm"] != "0.32.0"
    ):
        raise ValueError("measurement or source differs from freeze")
    return score_rows(f, raw)


def score_rows(f, raw):
    """Score paired timings after the caller verifies the experiment binding."""
    errors, pairs, details, cases = defaultdict(list), [], [], {}
    for locked, obs in zip(f["rows"], raw["rows"], strict=True):
        lengths, hit = locked["lengths"], locked["hit"]
        if (lengths, hit) != (obs["lengths"], obs["hit"]):
            raise ValueError("holdout changed")
        expected = locked["forecast"]
        actual = obs["steps"][-1]
        topology(expected["requests"], expected["schedule"], actual)
        if len(obs["steps"]) != (2 if max(lengths) > 8192 else 1):
            raise ValueError("unexpected prefill chunk boundaries")
        if any(
            len(path["samples"]) != 9 or path["services"]
            for path in (actual["native"], actual["control"])
            if path is not None
        ):
            raise ValueError("expected nine uninstrumented graph timings")
        s = actual["native"]["samples"]
        pred, ref = expected["latency_us"], median(s)
        group = "chunk" if max(lengths) > 8192 else "prefix" if hit > 128 else "prompt"
        split = expected["decoder_graph_tokens"] is not None
        if hit > 128 and split:
            group = "combined"
        row = dict(
            lengths=lengths,
            hit=hit,
            group=group,
            actual_us=ref,
            predicted_us=pred,
            ape=abs(pred / ref - 1) * 100,
        )
        if split:
            c = actual["control"]["samples"]
            base = expected["untrimmed_us"]
            row.update(saved_us=median(c) - ref, predicted_saved_us=base - pred)
            pairs.append(
                dict(axis="trim", lengths=lengths, hit=hit, **compare(c, s, {"model": base}, {"model": pred}))
            )
            errors["control"].append(100 * abs(base / median(c) - 1))
        cases[tuple(lengths), hit] = (s, {"model": pred})
        details.append(row)
        for label in ("overall", group, "split" if split else "whole"):
            errors[label].append(row["ape"])
    for (lengths, hit), (s, p) in cases.items():
        if hit > 128 and (lengths, 0) in cases:
            c, b = cases[lengths, 0]
            pairs.append(dict(axis="prefix", lengths=lengths, hit=hit, **compare(c, s, b, p)))
    stats = {key: dict(n=len(x), **percentiles(x)) for key, x in errors.items()}
    directions = {
        key: direction_summary([p for p in pairs if key in ("all", p["axis"])], "model")
        for key in ("all", "trim", "prefix")
    }
    passed = all(x["p50"] < 15 and x["p90"] < 30 for x in stats.values()) and directions["all"]["passed"]
    body = dict(
        frozen_id=f["id"],
        holdout_id=raw["id"],
        passed=passed,
        errors=stats,
        directions=directions,
        details=details,
        pairs=pairs,
    )
    return dict(body, id=digest(body))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["freeze", "score", "publish"])
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--holdout", type=Path)
    a = ap.parse_args()
    source = verified(a.source)
    if a.mode == "freeze":
        result = freeze(source)
    else:
        result = score(source, verified(a.holdout))
        print(result["errors"], result["directions"])
        if a.mode == "publish":
            if not result["passed"]:
                raise ValueError("holdout gate failed")
            result = source["profile"]
    persist(a.out, result)
