"""Define disjoint primitive and worker panels using only geometry."""

import argparse
import json
from pathlib import Path

from harness.ops_shapes import DEFAULT_CATALOG, read


BATCHES = (1, 2, 4, 8, 12, 16)
HISTORY = (
    (128, 32),
    (512, 64),
    (768, 128),
    (1024, 192),
    (2048, 256),
    (4096, 512),
    (6144, 256),
    (7168, 128),
)
PRIMITIVE_BATCHES = (1, 4, 12)
PROMPT_TOKENS = (96, 192, 384, 768, 1536, 3072)
GDN_PRIMITIVE_TOKENS = (16, 24, 48, 80, *PROMPT_TOKENS)
KEY_TOKENS = (79, 159, 319, 639, 1279, 2559, 5119, 7935)
DENSE_HEADS = (1, 8, 32)
PHASES = ("prefill", "chunk", "decode")


def row(kind, group, phase, b, q, p, **extra):
    return dict(
        kind=kind,
        cohort=group,
        phase=phase,
        b=b,
        q=q,
        p=p,
        id=f"{group}-{phase}-b{b}-q{q}-p{p}",
        **extra,
    )


def choose(rows, count=24):
    """Choose across the ordered domain without looking at measured latency."""
    rows = sorted(set(rows))
    if len(rows) < count:
        raise ValueError("fewer source geometries than required")
    return [rows[i * (len(rows) - 1) // (count - 1)] for i in range(count)]


def panels(catalog):
    source = list(read(catalog))
    primitive, holdout = [], []
    for cache in ("bf16", "fp8"):
        for heads in DENSE_HEADS:
            for phase in PHASES:
                group = f"dense-{heads}-{cache}-{phase}"
                if phase == "decode":
                    geometry = [
                        (b, 1, k - 1) for b in PRIMITIVE_BATCHES for k in KEY_TOKENS
                    ]
                elif phase == "prefill":
                    geometry = [
                        (b, q, 0) for b in PRIMITIVE_BATCHES for q in PROMPT_TOKENS
                    ]
                else:
                    geometry = [
                        (b, q // 2, p + 16)
                        for b in PRIMITIVE_BATCHES
                        for p, q in HISTORY
                    ]
                    geometry += [
                        (b, q, p)
                        for b in (1, 4)
                        for q in (64, 128, 256, 384, 512)
                        for p in (1072, 4144, 6192)
                    ]
                options = dict(cache=cache, kv_heads=heads)
                primitive.extend(
                    row("dense", group, phase, b, q, p, **options)
                    for b, q, p in geometry
                )
                if phase == "chunk":
                    candidates = [(b, q, p) for b in BATCHES for p, q in HISTORY]
                else:
                    catalog_phase = "context" if phase == "prefill" else "generation"
                    candidates = [
                        (v["batch"], v["query"], v["past"])
                        for v in source
                        if v["phase"] == catalog_phase
                        and v["B200"]
                        and (v["q_heads"], v["kv_heads"], v["qk_dim"], v["window"])
                        == (
                            32,
                            8 if phase == "decode" and heads == 32 else heads,
                            128,
                            0,
                        )
                        and v["kv_dtype"] == ("bfloat16" if cache == "bf16" else cache)
                        and v["batch"] <= 16
                        and 32 <= v["query"] + v["past"] <= 8192
                        and (phase == "decode" or v["query"] <= 4096)
                        and v["batch"] * v["query"] <= 32768
                    ]
                holdout.extend(
                    row("dense", group, phase, b, q, min(p, 8190), **options)
                    for b, q, p in choose(set(candidates) - set(geometry))
                )
    for phase in PHASES:
        group = f"gdn-{phase}"
        geometry = (
            [(b, 1, k - 1) for b in BATCHES for k in (256, 1024, 2048, 4096)]
            if phase == "decode"
            else [
                (b, q, p if phase == "chunk" else 0)
                for b in BATCHES
                for p, q in HISTORY
            ]
        )
        calibration = (
            [
                (b, q, 1536 if phase == "chunk" else 0)
                for b in PRIMITIVE_BATCHES
                for q in GDN_PRIMITIVE_TOKENS
            ]
            if phase != "decode"
            else []
        )
        holdout.extend(
            row("gdn", group, phase, b, q, p)
            for b, q, p in choose(set(geometry) - set(calibration))
        )
        if phase != "decode":
            worker_lengths = {
                r["q"] for r in holdout if r["cohort"] == group and r["b"] == 2
            }
            calibration.extend(
                (2, q, 1536 if phase == "chunk" else 0)
                for q in GDN_PRIMITIVE_TOKENS
                if q not in worker_lengths
            )
        primitive.extend(row("gdn", group, phase, b, q, p) for b, q, p in calibration)
    holdout.extend(
        row("kda", "kda-decode", "decode", b, 1, p, heads=96)
        for b in BATCHES
        for p in (255, 1023, 2047, 4095)
    )
    primitive.extend(
        row("kda", "kda-decode", "decode", b, 1, 0, heads=96)
        for b in (1, 2, 3, 5, 7, 9, 11, 14, 16)
    )
    return primitive, holdout


def dispatch_panel():
    """Exercise backend selection without using these timings for acceptance."""
    fixtures = [
        ("mla", "mla-history", ("chunk",), {}),
        ("gated", "kimi-gated", ("decode",), {"heads": 96}),
        ("kda", "kimi-kda", PHASES, {"heads": 96}),
        ("gdn", "qwen-gdn", PHASES, {}),
        ("dsa", "dsa-bf16-h128", PHASES, {"heads": 128, "cache": "bf16"}),
        ("dsa", "dsa-bf16-h16", PHASES, {"heads": 16, "cache": "bf16"}),
        ("dsa", "dsa-fp8-h128", PHASES, {"heads": 128, "cache": "fp8"}),
        ("dcp", "dcp-dense", ("decode",), {}),
        ("pcp", "pcp-mla", ("prefill", "chunk"), {}),
        ("v4", "v4-mixed", PHASES, {"ratio": 0, "mixed": True}),
    ]
    fixtures.extend(
        (kind, f"{kind}-{ratio}", PHASES, {"ratio": ratio})
        for kind, ratios in (("v4", (0, 4, 128)), ("v41", (0, 1, 2)))
        for ratio in ratios
    )
    cases = [
        row(
            kind,
            group,
            phase,
            b,
            1 if phase == "decode" else 128,
            p if phase != "prefill" else 0,
            **extra,
        )
        for kind, group, phases, extra in fixtures
        for phase in phases
        for b, p in (
            (1, 511 if phase == "decode" else 512),
            (4, 4095 if phase == "decode" else 4096),
        )
    ]
    cases.extend(
        row(kind, group, "decode", b, 1, 4095, draft_tokens=3)
        for kind, group in (("gdn", "gdn-spec"), ("kda", "kda-spec"))
        for b in (1, 4)
    )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(
        ("primitive", "holdout", "dispatch"),
        (*panels(args.catalog), dispatch_panel()),
        strict=True,
    ):
        (args.output / f"{name}.json").write_text(
            json.dumps({"rows": rows}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
