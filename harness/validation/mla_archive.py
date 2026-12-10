"""Read-only paired B200/B300 MLA comparison. Parquet latency is milliseconds."""

import argparse
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from harness.native import persist, sha
from harness.validation.mla_module import ROOT, pred


def stats(pairs):
    if not pairs:
        return dict(n=0, p50=None, p90=None, passed=False)
    pred_us, real = np.asarray(pairs).T
    if not np.isfinite([pred_us, real]).all() or min(real) <= 0 or min(pred_us) <= 0:
        raise ValueError("invalid latency")
    err = 100 * (pred_us / real - 1)
    a, b = np.percentile(abs(err), [50, 90])
    return dict(
        n=len(real),
        p50=float(a),
        p90=float(b),
        median_bias_pct=float(np.median(err)),
        passed=bool(a < 15 and b < 30),
    )


KEY = (
    "model",
    "architecture",
    "tp_size",
    "batch_size",
    "num_heads",
    "isl",
    "step",
    "mla_dtype",
    "kv_cache_dtype",
    "gemm_type",
)


def compare(archive, out):
    import pyarrow.parquet as pq

    tables = {}
    scores = defaultdict(list)
    groups = defaultdict(list)
    skips = Counter()
    sources = {}
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "module_archive_rows.csv.gz", "xt") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "phase",
                *KEY,
                "b200_backend",
                "b300_backend",
                "b200_real_us",
                "b300_real_us",
                "b200_pred_us",
                "b300_pred_us",
                "exclusion",
            )
        )
        for phase in ("context", "generation"):
            for sku in ("b200", "b300"):
                folder = archive / f"{sku}_sxm" / "vllm/0.24.0"
                path = folder / f"mla_{phase}_module_perf.parquet"
                sources[f"{sku}/{phase}"] = sha(path)
                sources[f"{sku}/meta"] = sha(folder / "collection_meta.yaml")
                table = {}
                for r in pq.read_table(path).to_pylist():
                    key = tuple(r[k] for k in KEY)
                    if key in table or key[:3] != (
                        "deepseek-ai/DeepSeek-V3",
                        "DeepseekV3ForCausalLM",
                        1,
                    ):
                        raise ValueError((path, key))
                    table[key] = (r["latency"] * 1000, r["kernel_source"])
                tables[sku] = table
            if tables["b200"].keys() != tables["b300"].keys():
                raise ValueError("unmatched archive keys")
            for key, (real200, backend) in sorted(tables["b200"].items()):
                real300, back300 = tables["b300"][key]
                _, _, _, b, h, q, s, compute, cache, gemm = key

                def dtype(x):
                    return "bf16" if x == "bfloat16" else x

                c = dict(
                    b=b,
                    h=h,
                    q=q,
                    p=s if phase == "context" else s - 1,
                    compute=dtype(compute),
                    cache=dtype(cache),
                    gemm=dtype(gemm),
                    phase=phase,
                )
                if (
                    phase == "context"
                    and q == 1
                    and backend == back300 == "FLASHINFER_MLA"
                ):
                    c.update(phase="generation", compute="bf16")
                if phase == "generation" and (q != 1 or s < 1):
                    raise ValueError("unexpected generation lengths")
                forecasts = {}
                reason = ""
                for sku, real in (("b200", real200), ("b300", real300)):
                    est = pred(c, sku)
                    if est["status"] != "estimated":
                        reason = est["reason"]
                        continue
                    t = est["latency_us"]
                    forecasts[sku] = t
                    scores[phase, sku].append((t, real))
                    groups[phase, sku, compute, cache, gemm].append((t, real))
                if reason:
                    skips[phase, reason] += 1
                scores[phase, "copy_b200_to_b300"].append((real200, real300))
                writer.writerow(
                    (
                        phase,
                        *key,
                        backend,
                        back300,
                        real200,
                        real300,
                        forecasts.get("b200"),
                        forecasts.get("b300"),
                        reason,
                    )
                )
    report = dict(
        source_sha256=sources,
        latency_unit="us",
        absolute_percentage_error={"/".join(k): stats(v) for k, v in scores.items()},
        cohorts={"/".join(k): stats(v) for k, v in groups.items()},
        exclusions={"/".join(k): v for k, v in skips.items()},
        single_query_context="both archived kernel witnesses FLASHINFER_MLA; use one-query absorbed decode",
        transfer="target GEMM library profile and same-route attention resource scaling; no B300 fit",
    )
    persist(out / "module_archive_score.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--archive",
        type=Path,
        default=ROOT.parent / "ops_simu/data/mla_module/calibration",
    )
    p.add_argument("--out", type=Path, default=ROOT / "reports/migration/b200_to_b300/mla")
    a = p.parse_args()
    compare(a.archive, a.out)
