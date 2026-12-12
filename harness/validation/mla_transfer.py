"""Replay every archive row, preserving the source-protocol copy control."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla import deepgemm as mla_deepgemm, resident as mla_resident
from attention_sim.runtime import predict
from harness.native import persist, sha
from harness.validation.mla_archive import stats
from harness.validation.mla_confirmation import RAW, ROOT
from harness.validation.mla_eval import verified
from harness.validation.mla_module import pred
from harness.validation.mla_release import spec


def score(detail_writer=None):
    groups = defaultdict(list)
    ratios = defaultdict(list)
    local = {}
    diagnostic = []
    for r in verified(RAW / "module_confirmation.json")["rows"]:
        if r["case"]["split"] == "archive_anchor":
            local[tuple(sorted(r["case"].items()))] = r
    norm = verified(RAW / "module_norm_scenario.json")
    for r in norm["rows"]:
        c = r["case"]
        key = tuple(sorted(c.items()))
        src = local[key]
        groups["local_norm_default_over_pinned/" + c["phase"]].append(
            (r["archive_protocol_us"], src["archive_protocol_us"])
        )
        diagnostic.append(
            dict(
                case=c,
                pinned_us=src["archive_protocol_us"],
                native_us=r["archive_protocol_us"],
                kernels_changed=set(src["kernels"]) != set(r["kernels"]),
            )
        )
    by_anchor = {
        (
            d["case"]["phase"],
            d["case"]["b"],
            d["case"]["h"],
            d["case"]["q"],
            d["case"]["p"],
            d["case"]["compute"],
            d["case"]["cache"],
            d["case"]["gemm"],
        ): d
        for d in diagnostic
    }
    source = ROOT / "reports/migration/b200_to_b300/mla/module_archive_rows.csv.gz"
    with gzip.open(source, "rt") as f:
        for row in csv.DictReader(f):
            phase = row["phase"]
            b, h, q, step = [
                int(row[k]) for k in ("batch_size", "num_heads", "isl", "step")
            ]
            compute, cache, gemm = [
                row[k].replace("bfloat16", "bf16")
                for k in ("mla_dtype", "kv_cache_dtype", "gemm_type")
            ]
            p = step if phase == "context" else step - 1
            c = dict(
                phase=phase, b=b, h=h, p=p, q=q, compute=compute, cache=cache, gemm=gemm
            )
            if phase == "context" and q == 1:
                if (
                    row["b200_backend"] != row["b300_backend"]
                    or row["b200_backend"] != "FLASHINFER_MLA"
                ):
                    raise ValueError("unknown context dispatch")
                c.update(phase="generation", compute="bf16")
            values = {}
            for sku in ("b200", "b300"):
                a = pred(c, sku)
                v = mla_deepgemm.correct(
                    mla_resident.correct(a, b, h, q, gemm, sku), b, h, q, sku
                )
                t = v["latency_us"]
                m = float(row[sku + "_real_us"])
                values[sku] = (t, m)
                for name in (phase, "/".join((phase, compute, cache, gemm))):
                    groups[sku + "/" + name].append((t, m))
            t, m = values["b300"]
            s, n = values["b200"]
            ratios[phase].append((s / t, n / m))
            if detail_writer is not None:
                detail_writer.writerow(
                    [
                        phase,
                        b,
                        h,
                        q,
                        step,
                        compute,
                        cache,
                        gemm,
                        s,
                        n,
                        t,
                        m,
                        100 * abs(s / n - 1),
                        100 * abs(t / m - 1),
                    ]
                )
            anchor = by_anchor.get((phase, b, h, q, p, compute, cache, gemm))
            if anchor:
                delta = anchor["native_us"] - anchor["pinned_us"]
                groups["b300_anchor/point/" + phase].append((t, m))
                groups["b300_anchor/native_norm_scenario/" + phase].append(
                    (t + delta, m)
                )
                anchor.update(
                    b300_real_us=m,
                    b300_point_us=t,
                    b300_native_norm_scenario_us=t + delta,
                )

    examples = {}
    for phase, q, p in (("generation", 1, 8191), ("context", 128, 0)):
        c = dict(
            phase=phase, b=4, h=64, p=p, q=q, cache="bf16", compute="bf16", gemm="bf16"
        )
        examples[phase] = {
            sku: predict(spec(c, sku)) for sku in ("b200", "b300", "dv100p", "dv105")
        }
    with gzip.open(source, "rb") as f:
        rows_digest = hashlib.sha256(f.read()).hexdigest()
    return dict(
        original_parquet_sha256=json.loads(
            (ROOT / "reports/migration/b200_to_b300/mla/module_archive_score.json").read_text()
        )["source_sha256"],
        uncompressed_archive_rows_sha256=rows_digest,
        errors={k: stats(v) for k, v in sorted(groups.items())},
        speedup_error={k: stats(v) for k, v in ratios.items()},
        norm_diagnostic=diagnostic,
        examples=examples,
        scope="all matched TP1 DeepSeek-V3 rows; trace-labeled q=1 context routed to decode. B300 archive never used to calibrate any parameter.",
    )


def export_rows(path):
    with gzip.open(path, "xt", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "phase",
                "batch",
                "heads",
                "isl",
                "step",
                "compute",
                "cache",
                "gemm",
                "b200_pred_us",
                "b200_measured_us",
                "b300_pred_us",
                "b300_measured_us",
                "b200_ape_pct",
                "b300_ape_pct",
            ]
        )
        return score(writer)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--norm-dir", type=Path, required=True)
    a = p.parse_args()
    from harness.suites.mla_module import SUITE

    suite = verified(SUITE)
    obs = [
        json.loads((a.norm_dir / f"{i}.json").read_text())
        for i, c in enumerate(suite["rows"])
        if c["split"] == "archive_anchor"
    ]
    if any(
        r["suite_id"] != suite["id"]
        or not r["graph"]
        or r.get("norm_scenario") != "native framework default"
        for r in obs
    ):
        raise ValueError("invalid norm scenario")
    obj = dict(rows=obs, suite_id=suite["id"])
    persist(RAW / "module_norm_scenario.json", dict(obj, id=digest(obj)))
    persist(
        ROOT / "reports/migration/b200_to_b300/mla/transfer_score.json",
        export_rows(ROOT / "reports/migration/b200_to_b300/mla/module_transfer_rows.csv.gz"),
    )
