"""Frozen full-module forecasts and the vLLM 0.24 archive-protocol reference replay."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from attention_sim.hardware.loader import digest
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.mla_acceptance import direction
from harness.validation.mla_archive import stats
from harness.validation.mla_confirmation import RAW, ROOT
from harness.validation.mla_eval import verified

LOCK = ROOT / "reports/b200/mla/release_frozen.json"


def spec(c, target, protocol="native"):
    return dict(
        family="mla",
        boundary="module",
        phase=c["phase"],
        target_spec=target,
        q_heads=c["h"],
        kv_dtype=c["cache"],
        prefill_compute_dtype=c["compute"],
        projection_dtype=c["gemm"],
        projection_protocol=protocol,
        requests=[
            dict(id=str(i), query_tokens=c["q"], past_tokens=c["p"])
            for i in range(c["b"])
        ],
    )


def freeze():
    rows = []
    values = []
    for phase in ("generation", "context"):
        for i in range(24):
            b = (
                (1, 2, 4, 8, 16, 32)[i % 6]
                if phase == "generation"
                else (1, 2, 4, 8)[i % 4]
            )
            h = (1, 2, 4, 8, 16, 32, 64, 128)[(i + i // 8) % 8]
            q = (41, 119, 357, 1079)[i // 6] if phase == "context" else 1
            p = 0 if phase == "context" else (100, 452, 1662, 5118)[i // 6]
            for comp, cache in (("bf16", "bf16"), ("bf16", "fp8"), ("fp8", "fp8")):
                if phase == "generation" and comp == "fp8":
                    continue
                for g in ("bf16", "fp8_block", "nvfp4"):
                    c = dict(
                        split="release_blind",
                        phase=phase,
                        b=b,
                        h=h,
                        q=q,
                        p=p,
                        compute=comp,
                        cache=cache,
                        gemm=g,
                    )
                    r = predict(spec(c, "b200"))
                    rows.append(c)
                    values.append(r["latency_us"])
    obj = dict(
        rows=rows,
        forecast_us=values,
        protocol="final joint panel, actual vLLM 0.24 archive timing, TP1, precision and phase groups fixed",
    )
    persist(LOCK, dict(obj, id=digest(obj)))


def score():
    lock = verified(LOCK)
    raw = verified(RAW / "release_confirmation.json")
    groups = defaultdict(list)
    geometries = defaultdict(dict)
    directions = defaultdict(list)
    failures = []
    if raw["forecast_id"] != lock["id"]:
        raise ValueError("unmatched final forecast")
    for c, t, r in zip(lock["rows"], lock["forecast_us"], raw["rows"], strict=True):
        if c != r["case"] or r["suite_id"] != lock["id"]:
            raise ValueError("mismatched shape")
        if "error" in r:
            failures.append(dict(case=c, error=r["error"]))
            continue
        if not r["graph"]:
            raise ValueError("unexpected eager fallback")
        actual = r["archive_protocol_us"]
        for key in (
            c["phase"],
            "/".join(c[k] for k in ("phase", "compute", "cache", "gemm")),
        ):
            groups[key].append((t, actual))
        geometries[
            tuple(c[k] for k in ("phase", "b", "h", "q", "p", "compute", "cache"))
        ][c["gemm"]] = (t, actual)
    for key, v in geometries.items():
        for g in ("fp8_block", "nvfp4"):
            if "bf16" in v and g in v:
                directions[key[0] + "/" + g].append(
                    (v["bf16"][0], v[g][0], v["bf16"][1], v[g][1])
                )
    return dict(
        role="historical_reference",
        vllm="0.24.0",
        forecast_id=lock["id"],
        raw_id=raw["id"],
        errors={k: stats(v) for k, v in sorted(groups.items())},
        interventions={k: direction(v) for k, v in sorted(directions.items())},
        failures=failures,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze", "score"))
    p.add_argument("--work", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        freeze()
    else:
        l = verified(LOCK)
        obj = dict(
            forecast_id=l["id"],
            rows=[
                json.loads((a.work / f"{i}.json").read_text())
                for i in range(len(l["rows"]))
            ],
        )
        persist(RAW / "release_confirmation.json", dict(obj, id=digest(obj)))
        persist(ROOT / "reports/b200/mla/release_reference024_score.json", score())
