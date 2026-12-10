"""Summarize final B200 measurements by native path, phase and timed boundary."""

import argparse
import json
from pathlib import Path

from harness.native import persist, sha

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports/b200"
# Multiple candidates sometimes share a report. Select the released path for
# each test, retaining the other candidates' raw evidence in their own files.
SUITES = (
    ("v4/indexer_score", "V4.0 CSA indexer", None, None),
    ("dsa/reuse_score", "DSA prepared physical sparse core", "by_layout", None),
    ("v4/decode_score", "V4.0 decode core", "by_variant", None),
    ("v4/timing_score", "V4.0 main compressor", None, None),
    (
        "v4/core_timing_score",
        "V4.0 core",
        None,
        ("swa_prefill", "swa_chunk", "csa_direct", "csa_split"),
    ),
    ("v4/length_score", "V4.0 prefill core", None, None),
    ("v4/weights_score", "V4.0 FP8 block whole module", None, None),
    ("v4/v41_score", "V4.1 prepared decode core", None, None),
    (
        "v4/v41_prompt_score",
        "V4.1 prepared prefill core",
        None,
        ("prefill_c1", "chunk_c1", "prefill_c2", "chunk_c2"),
    ),
    ("v4/v41_swa_score", "V4.1 prepared prefill core", None, None),
    ("v4/candidates_score", "V4.1 prepared candidate block operations", None, None),
    ("delta/kda_score", "KDA FLA core", None, None),
    ("delta/gdn_score", "GDN FLA core", None, None),
    ("delta/fused_score", "KDA native fused decode", None, None),
    ("delta/packed_score", "GDN packed decode", None, None),
    ("delta/kda_prompt_score", "KDA native prompt", None, None),
    ("delta/gdn_prompt_score", "GDN native prompt", None, None),
    ("delta/draft_score", "FLA speculative checkpoint core", None, None),
    ("delta/cache_score", "FLA rotating state core", "by_family", None),
    ("cp/score", "CP FP32 partial-output merge", None, ("",)),
    ("cp/exchange_score", "DCP head scatter", None, ("",)),
    ("cp/attention_score", "Two-rank fixed MHA core", None, None),
)


def report():
    rows = []
    for name, boundary, key, select in SUITES:
        file = REPORTS / (name + ".json")
        data = json.loads(file.read_text())
        if key:
            data = data[key]
        if "p50" in data:
            data = {"": data}
        for group in data if select is None else select:
            metric = data[group]
            rows.append(
                dict(
                    boundary=boundary,
                    group=group,
                    n=metric["n"],
                    p50=metric["p50"],
                    p90=metric["p90"],
                    median_absolute_us=metric.get("median_absolute_us"),
                    passed=metric["p50"] < 15 and metric["p90"] < 30,
                    source=file.relative_to(REPORTS.parent).as_posix(),
                    source_sha256=sha(file),
                )
            )
    return dict(
        scope="released local B200 suites for physical DSA, V4, KDA, GDN and CP; earlier dense, MLA, DSA remain separately reported",
        metric="100*abs(predicted/measured-1), local GPU median per measured case; thresholds strictly P50<15 and P90<30",
        counting="sum of timed observations per boundary; identical shapes at core and module are separate timings",
        groups=len(rows),
        passing_groups=sum(r["passed"] for r in rows),
        observations=sum(r["n"] for r in rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    persist(p.parse_args().out, report())
