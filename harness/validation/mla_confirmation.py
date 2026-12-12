"""Freeze disjoint native confirmation geometries and score paired interventions."""

import json
from pathlib import Path

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla.decode import shape_spec
from attention_sim.runtime import predict
from harness.native import persist

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "reports/b200/mla/native_confirmation.json"
RAW = ROOT / "data/raw/b200/mla"


def historical_inputs():
    # Fixed before native confirmation; subsequent raw results cannot alter the split.
    raw_names = "chunk_example chunk_gemm chunk_holdout chunk_precision_example chunk_precision_holdout chunk_precision_primitives chunk_primitives confirmation fp8_decode fp8_io fp8_prepare fp8_workers gated_epilogue gated_holdout gated_primitives holdout intervention nonsplit_holdout nonsplit_primitives parity prefill_dispatch prefill_holdout prefill_precision_holdout prefill_precision_routes prefill_primitives prefill_split_holdout prefill_split_primitives primitives projected_holdout projected_primitives ragged_primitives traffic worker_intervention worker_io workers".split()
    suites = "chunk confirmation fp8_decode prefill_nonsplit prefill_precision prefill_split prefill_suite suite".split()
    return [
        *(RAW / (n + ".json") for n in raw_names),
        *(ROOT / "configs/suites/mla" / (n + ".json") for n in suites),
    ]


def freeze():
    seen = set()

    def scan(item):
        if isinstance(item, dict):
            if (
                "shape" in item
                and isinstance(item["shape"], list)
                and all(type(x) is int for x in item["shape"])
            ):
                seen.add(tuple(item["shape"]))
            for val in item.values():
                scan(val)
        elif isinstance(item, list):
            if len(item) in (3, 4) and all(type(x) is int for x in item):
                seen.add(tuple(item))
            else:
                for val in item:
                    scan(val)

    for path in historical_inputs():
        if path.name.startswith("confirm_"):
            continue
        scan(json.loads(path.read_text()))
    rows = []
    for i in range(20):
        b = (1, 4, 12, 24, 32)[i % 5]
        h = 128
        k = (131, 1013, 4079, 8129)[i // 5]
        while (b, h, k) in seen:
            k += 1
        spec = shape_spec(b, h, k)
        rows.append(
            dict(
                suite="decode",
                shape=[b, h, k],
                forecast={
                    d: predict(dict(spec, kv_dtype=d))["core_us"]
                    for d in ("bf16", "fp8")
                },
            )
        )
        b, h = (1, 2)[i % 2], (4, 8, 16, 32)[i % 4]
        p, q = (1089, 1601, 2113, 2689, 3201)[i // 4], (17, 33, 65, 97)[i % 4]
        while (b, h, p, q) in seen:
            p += 1
        spec = dict(
            family="mla",
            q_heads=h,
            requests=[dict(id=str(j), past_tokens=p, query_tokens=q) for j in range(b)],
        )
        for w in (512, 2048):
            for d in ("bf16", "fp8"):
                r = predict(
                    dict(spec, workspace_tokens=w, kv_dtype=d, boundary="forward_mha")
                )
                rows.append(
                    dict(
                        suite="chunk",
                        shape=[b, h, p, q],
                        workspace=w,
                        dtype=d,
                        forecast=r["boundary_us"],
                        segments=len(r["schedule"]["chunks"]),
                    )
                )
        h = (12, 24, 48, 96)[i % 4]
        b, k = ((3, 89), (7, 3073), (31, 193), (255, 33), (512, 37))[i // 4]
        while (b, h, k) in seen:
            k += 1
        r = predict(dict(shape_spec(b, h, k), boundary="gated_module"))
        rows.append(
            dict(
                suite="gated",
                shape=[b, h, k],
                forecast=dict(r["service_us"], module=r["latency_us"]),
                mode=r["projection_mode"],
            )
        )
    obj = dict(
        rows=rows,
        protocol="Geometry held out across historical splits and precision; median of seven graph replays; informative paired change >=10% in measured time; strict P50<15%, P90<30%, direction>=85%.",
    )
    persist(LOCK, dict(obj, id=digest(obj)))


if __name__ == "__main__":
    freeze()
