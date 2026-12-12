"""Freeze and replay compiled-worker MLA calibration and acceptance."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.mla.worker_module import PROFILE
from attention_sim.runtime import predict
from harness.calibration.mla_worker_module import build
from harness.native import persist
from harness.suites.mla_worker_module import PANEL
from harness.validation.mla_acceptance import direction
from harness.validation.mla_archive import stats
from harness.validation.mla_eval import verified
from harness.validation.mla_release import RAW, ROOT, spec

REPORTS = ROOT / "reports/b200/mla"
PRIMITIVES = RAW / "worker_module_primitives.json"
OBSERVATIONS = RAW / "worker_module_holdout.json.gz"
FORECAST = REPORTS / "worker_module_frozen.json"
SCORE = REPORTS / "worker_module_score.json"


def case_spec(case, target="b200"):
    req = spec(case, target)
    del req["projection_protocol"]
    return dict(
        req,
        execution="vllm_worker",
        capture_max_length=case.get("capture_max_length", 8192),
    )


def cohort(c):
    return "/".join(c[k] for k in ("phase", "compute", "cache", "gemm"))


def calibrate(work):
    panel = verified(PANEL)
    rows = []
    for section in (
        "glue-final",
        "native-cap",
        "proj-bf16",
        "proj-fp8_block",
        "proj-nvfp4",
    ):
        rows.extend(
            json.loads(f.read_text()) for f in sorted((work / section).glob("*.json"))
        )
    if len(rows) != 305:
        raise ValueError(f"expected 305 primitive cases, got {len(rows)}")
    raw = {
        "rows": rows,
        "device": "NVIDIA B200",
        "capture_max_length": 8192,
        "vllm": "0.32.0",
        "candidate_routes": sorted({cohort(c) for c in panel["rows"]}),
    }
    persist(PRIMITIVES, dict(raw, id=digest(raw)))
    persist(ROOT / "data/profiles/b200" / PROFILE, build(PRIMITIVES))


def freeze():
    panel = verified(PANEL)
    values = [predict(case_spec(c)) for c in panel["rows"]]
    obj = {
        "suite_id": panel["id"],
        "profile_id": read_profile(PROFILE)["id"],
        "rows": panel["rows"],
        "forecast_us": [r.get("latency_us") for r in values],
    }
    persist(FORECAST, dict(obj, id=digest(obj)))


def combine(work, forecast=FORECAST, observations=OBSERVATIONS):
    panel = verified(forecast)
    lookup = {}
    for p in sorted(work.glob("*/*.json")):
        r = json.loads(p.read_text())
        key = tuple(sorted(r["case"].items()))
        if key in lookup:
            raise ValueError(f"duplicate worker sample {p}")
        lookup[key] = r
    raw = {
        "forecast_id": panel["id"],
        "rows": [
            lookup.get(
                tuple(sorted(c.items())),
                {"case": c, "error": "no valid worker measurement"},
            )
            for c in panel["rows"]
        ],
    }
    with observations.open("xb") as out:
        out.write(
            gzip.compress(
                json.dumps(dict(raw, id=digest(raw)), separators=(",", ":")).encode(),
                mtime=0,
            )
        )


def residual(row, predicted):
    """Assign known kernels by their position between compiled layer boundaries."""
    events = row["timeline"]
    names = [e["kernel"].lower() for e in events]
    phase = "generation" if any("pagedkvdense" in name for name in names) else "context"
    first_rope = next(i for i, name in enumerate(names) if name == "triton_poi_fused_1")
    norm = next(i for i, name in enumerate(names) if name == "triton_red_fused_2")
    query_rope = next(
        i
        for i, name in enumerate(names)
        if "clone_copy_expand_index_mul_neg_slice" in name
    )
    write = next(i for i, name in enumerate(names) if "concat_and_cache_mla" in name)
    core = next(
        i
        for i, name in enumerate(names)
        if "fmhasm" in name or "flashattentionforward" in name
    )
    core_end = core + 1
    while core_end < len(events) and "fmhareduction" in names[core_end]:
        core_end += 1
    tagged = {
        "input_proj": events[:first_rope],
        "dual_norm": [events[norm]],
        "q_proj": events[norm + 1 : query_rope],
        "rope": [events[first_rope], *events[query_rope:write]],
        "kv_update": [events[write]],
        "core": events[core:core_end],
    }
    after = events[core_end:]
    if phase == "generation":
        if "core_reduction" in predicted:
            tagged["core"] = [events[core]]
            tagged["core_reduction"] = events[core + 1 : core_end]
        before = events[write + 1 : core]
        split = next(i for i, e in enumerate(before) if "cat" in e["kernel"].lower())
        tagged.update(q_absorb=before[:split], q_prepare=before[split:])
        start = next(
            (
                i
                for i, e in enumerate(after)
                if any(
                    k in e["kernel"].lower()
                    for k in (
                        "per_token_group_quant",
                        "cvt_fp16_to_fp4",
                        "deep_gemm::",
                        "blockscaledgemm",
                    )
                )
            ),
            None,
        )
        if start is None:
            # BF16 has two successive cuBLAS launches. Before any split-K
            # reductions identify the V projection by its position.
            start = 1
            while (
                start < len(after) and "splitkreduce" in after[start]["kernel"].lower()
            ):
                start += 1
        tagged.update(v_up=after[:start], output_proj=after[start:])
        if "output_quant" in predicted:
            outgoing = tagged["output_proj"]
            tagged["output_quant"] = [
                e
                for e in outgoing
                if "per_token_group_quant" in e["kernel"]
                or "cvt_fp16_to_fp4" in e["kernel"]
            ]
            tagged["output_proj"] = [
                e for e in outgoing if e not in tagged["output_quant"]
            ]
    else:
        before = events[write + 1 : core]
        concat = next(
            i for i, e in enumerate(before) if "concatmlak" in e["kernel"].lower()
        )
        convert = [
            e for e in before[:concat] if e["kernel"].startswith("void at::native::")
        ]
        tagged["current_kv_proj"] = [e for e in before[:concat] if e not in convert]
        tagged["current_concat"] = [before[concat]]
        tagged["qkv_convert"] = convert + before[concat + 1 :]
        tagged["prefill_output_copy"] = [
            e for e in after if e["kernel"].startswith("Memcpy DtoD")
        ]
        tagged["output_proj"] = [
            e for e in after if e not in tagged["prefill_output_copy"]
        ]
    assigned = {id(e) for values in tagged.values() for e in values}
    tagged["unattributed"] = [e for e in events if id(e) not in assigned]
    total = {k: sum(e["duration_us"] for e in v) for k, v in tagged.items()}
    return {
        k: {
            "trace_us": t,
            "predicted_us": predicted.get(k, 0),
            "delta_us": t - predicted.get(k, 0),
        }
        for k, t in sorted(total.items())
    }


def frozen_prediction(case, *, refined_decode=False, target="b200"):
    from attention_sim.paths.mla import worker_module as mla_worker_module

    req = case_spec(case, target)
    del req["execution"]
    return mla_worker_module.predict(req, refined_decode=refined_decode)


def score(forecast=FORECAST, observations=OBSERVATIONS, *, regression=False):
    lock = verified(forecast)
    with gzip.open(observations, "rt") as f:
        raw = json.load(f)
    if (
        digest({k: v for k, v in raw.items() if k != "id"}) != raw["id"]
        or raw["forecast_id"] != lock["id"]
    ):
        raise ValueError("worker observations mismatch")
    sections = defaultdict(list)
    planned = defaultdict(int)
    direction_pairs = defaultdict(dict)
    faults = defaultdict(list)
    worst = {}
    observed_reduction = {}
    refined = regression or "decode_profile_id" in lock
    spans = defaultdict(list)
    span_pairs = defaultdict(list)
    for c, p, r in zip(lock["rows"], lock["forecast_us"], raw["rows"], strict=True):
        group = cohort(c)
        planned[group] += 1
        if r["case"] != c:
            raise ValueError("worker row reorder")
        if "error" in r or p is None:
            faults[group].append(
                {"case": c, "error": r.get("error", "prediction unsupported")}
            )
            continue
        if (
            r["gpu"] != "NVIDIA B200"
            or r["vllm"] != "0.32.0"
            or r["cudagraph_mode"] != "FULL_AND_PIECEWISE"
        ):
            raise ValueError("worker runtime mismatch")
        backend = (
            "FLASHINFER_MLA"
            if c["phase"] == "generation"
            else "TRTLLM_RAGGED"
            if c["compute"] == "fp8"
            else "FLASH_ATTN"
        )
        samples = r["samples"]
        if len(samples) != 3 or any(
            s["page_size"] != 32
            or s["backend"] != backend
            or s.get("capture_max_length") != c.get("capture_max_length")
            for s in samples
        ):
            raise ValueError("worker route mismatch")
        if refined and c["phase"] == "generation":
            route = frozen_prediction(c, refined_decode=True)
            expected = route["external_reduction"]
            seen = {
                any("fmhaReductionKernel" in e["kernel"] for e in sample["timeline"])
                for sample in samples
            }
            observed_reduction[group] = observed_reduction.get(group, 0) + int(
                seen == {expected}
            )
            if (
                "decode_profile_id" in lock
                and route["decode_profile_id"] != lock["decode_profile_id"]
            ):
                raise ValueError("decode parameters differ from frozen forecast")
        if regression:
            p = frozen_prediction(c, refined_decode=True)["latency_us"]
        actual = median(s["busy_us"] for s in samples)
        span = median(s["span_us"] for s in samples)
        spans[c["phase"]].append(span / actual)
        if "capture_max_length" in c:
            span_pairs[c["phase"]].append((p, span))
        sections[group].append((p, actual))
        sections[c["phase"]].append((p, actual))
        key = tuple(c[k] for k in ("phase", "b", "h", "p", "q", "compute", "cache"))
        direction_pairs[key][c["gemm"]] = (p, actual)
        err = 100 * abs(p / actual - 1)
        if group not in worst or err > worst[group]["ape_pct"]:
            worst[group] = {
                "case": c,
                "predicted_us": p,
                "measured_us": actual,
                "ape_pct": err,
            }
            if "capture_max_length" in c:
                route = frozen_prediction(c, refined_decode=refined)
                if route["profile_id"] != lock["profile_id"]:
                    raise ValueError(
                        "current worker profile differs from frozen forecast"
                    )
                selected = min(
                    samples, key=lambda sample: abs(sample["busy_us"] - actual)
                )
                try:
                    worst[group]["stages"] = residual(selected, route["service_us"])
                except (IndexError, StopIteration):
                    worst[group]["stages"] = {
                        "error": "kernel sequence needs manual attribution"
                    }
    changes = defaultdict(list)
    for key, pairs in direction_pairs.items():
        for name in ("fp8_block", "nvfp4"):
            if "bf16" in pairs and name in pairs:
                pa, ma = pairs["bf16"]
                pb, mb = pairs[name]
                changes[key[0] + "/" + name].append((pa, pb, ma, mb))
    errors = {}
    for key in sorted(set(sections) | set(planned)):
        r = stats(sections[key])
        if key in planned:
            r.update(
                planned=planned[key], passed=r["passed"] and r["n"] == planned[key]
            )
        errors[key] = r
    result = {
        "forecast_id": lock["id"],
        "raw_id": raw["id"],
        "profile_id": lock["profile_id"],
        "boundary": "union of occupied GPU intervals from input GEMM through output projection",
        "passed_groups": sum(errors[k]["passed"] for k in planned),
        "errors": errors,
        "worst": worst,
        "failures": dict(faults),
        "directions": {k: direction(v) for k, v in sorted(changes.items())},
        "span_to_busy_median": {k: median(v) for k, v in sorted(spans.items())},
    }

    if refined:
        from attention_sim.paths.mla.worker_services import PROFILE as DECODE_PROFILE

        result["decode_profile_id"] = read_profile(DECODE_PROFILE)["id"]
        result["reduction_dispatch_matches"] = observed_reduction
    if span_pairs:
        result["span_errors"] = {
            phase: stats(pairs) for phase, pairs in sorted(span_pairs.items())
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("calibrate", "freeze", "score"))
    p.add_argument("--work", type=Path)
    a = p.parse_args()
    if a.action == "calibrate":
        calibrate(a.work)
    elif a.action == "freeze":
        freeze()
    else:
        combine(a.work)
        persist(SCORE, score())
