"""Freeze B200 worker continuation workloads and independent MQA probes."""

import argparse
import json
from pathlib import Path

from harness.suites.worker_attention import row


MQA_BATCH = (1, 2, 4, 8, 12, 16)
MQA_CONFIRM = (129, 513, 1057, 4161)
MQA_PROBES = (
    114,
    127,
    128,
    143,
    255,
    256,
    257,
    511,
    512,
    767,
    768,
    1023,
    1024,
    2048,
    4096,
    6144,
    7936,
)
PREFILL_Q = (48, 96, 192, 384, 768, 1536)
CHUNK_QK = ((256, 48), (512, 96), (1024, 192), (2048, 384), (4096, 192), (6144, 384))
DECODE_KV = (130, 510, 1026, 2050, 4098, 6146)
PHASES = ("prefill", "chunk", "decode")


def geometry(phase):
    if phase == "prefill":
        return [(b, q, 0) for b in (1, 2, 4, 8) for q in PREFILL_Q]
    if phase == "chunk":
        return [(b, q, p) for b in (1, 2, 4, 8) for p, q in CHUNK_QK]
    return [(b, 1, length - 1) for b in (1, 2, 4, 8) for length in DECODE_KV]


def panels():
    holdout, probes, routes, primitives = [], [], [], []
    for dtype in ("bf16", "fp8"):
        group = f"mqa-{dtype}"
        kwargs = {"cache": dtype, "kv_heads": 1}
        holdout.extend(
            row("dense", group, "decode", b, 1, k - 1, **kwargs)
            for b in MQA_BATCH
            for k in MQA_CONFIRM
        )
        probes.extend(
            row("dense", group, "decode", b, 1, k - 1, **kwargs)
            for b in MQA_BATCH
            for k in MQA_PROBES
        )
    fixtures = [
        ("mla", "mla-history", ("chunk",), {}),
        ("gated", "kimi-gated", ("decode",), {"heads": 96}),
        ("kda", "kimi-kda", ("prefill", "chunk"), {"heads": 96}),
        ("dsa", "dsa-bf16-h128", PHASES, {"heads": 128, "cache": "bf16"}),
        ("dsa", "dsa-bf16-h16", PHASES, {"heads": 16, "cache": "bf16"}),
        ("dsa", "dsa-fp8-h128", PHASES, {"heads": 128, "cache": "fp8"}),
        ("dcp", "dcp-dense", ("decode",), {}),
        ("pcp", "pcp-mla", ("prefill", "chunk"), {}),
        ("v4", "v4-swa", PHASES, {"ratio": 0}),
        ("v4", "v4-c4", PHASES, {"ratio": 4, "cache_block_size": 256}),
        (
            "v4",
            "v4-c128",
            PHASES,
            {"ratio": 128, "mixed": True, "cache_block_size": 256},
        ),
        ("v41", "v41-swa", PHASES, {"ratio": 0}),
        ("v41", "v41-c1", PHASES, {"ratio": 1}),
        ("v41", "v41-c2", PHASES, {"ratio": 2}),
        ("gdn", "gdn-spec", ("decode",), {"draft_tokens": 3}),
        ("kda", "kda-spec", ("decode",), {"draft_tokens": 3}),
    ]
    for kind, group, phases, options in fixtures:
        for phase in phases:
            for b, q, p in geometry(phase):
                if options.get("draft_tokens"):
                    p += 1024
                routes.append(row(kind, f"{group}-{phase}", phase, b, q, p, **options))
            if kind in ("mla", "gated", "dsa", "v4", "v41") or (
                kind == "kda" and not options.get("draft_tokens")
            ):
                if phase == "decode":
                    design = [
                        (b, 1, k - 1)
                        for b in (1, 3, 6, 8)
                        for k in (96, 320, 768, 1536, 2560, 5120, 7680)
                    ]
                elif phase == "prefill":
                    design = [
                        (b, q, 0)
                        for b in (1, 3, 6, 8)
                        for q in (64, 128, 256, 512, 1024)
                    ]
                else:
                    design = [
                        (b, q, p)
                        for b in (1, 3, 6, 8)
                        for q in (80, 160, 320)
                        for p in (384, 1536, 3584, 5632)
                    ]
                primitives.extend(
                    row(kind, f"{group}-{phase}", phase, b, q, p, **options)
                    for b, q, p in design
                )
    return {
        "mqa_holdout": holdout,
        "mqa_probes": probes,
        "worker": routes,
        "primitive": primitives,
    }


def resource_panels():
    sparse = [
        row(kind, f"{kind}-{label}-prefill", "prefill", b, q, 0, **options)
        for kind, label, options in (
            ("v4", "swa", {"ratio": 0}),
            ("v4", "c4", {"ratio": 4, "cache_block_size": 256}),
            ("v41", "swa", {"ratio": 0}), ("v41", "c1", {"ratio": 1}),
            ("v41", "c2", {"ratio": 2}),
        )
        for b in (1, 2, 4, 8) for q in (127, 129, 257, 511, 769, 1409)
    ]
    v41_extended = [
        row("v41", f"v41-{label}-{phase}", phase, b, q, p, ratio=ratio)
        for label, ratio in (("swa", 0), ("c1", 1), ("c2", 2))
        for b in (1, 2, 4, 8)
        for phase, geometries in (
            ("chunk", ((80, 256), (144, 512), (240, 1024), (272, 1536), (304, 3072), (328, 4096))),
            ("decode", ((1, 126), (1, 258), (1, 514), (1, 1058), (1, 2098), (1, 4194))),
        )
        for q, p in geometries
    ]
    return {
        "sparse": sparse,
        "v41_extended": v41_extended,
        "mqa": [
            row("dense", f"mqa-{dtype}", "decode", b, 1, k - 1, cache=dtype, kv_heads=1)
            for dtype in ("bf16", "fp8") for b in (1, 2, 4, 5, 8, 16)
            for k in (126, 258, 515, 1040)
        ],
        "dsa": [
            row("dsa", "dsa-bf16-h128-chunk", "chunk", b, q, p, heads=128, cache="bf16")
            for b in (1, 2, 4, 8)
            for q, p in ((64, 256), (128, 512), (128, 1024), (192, 1536), (256, 3072), (384, 4096))
        ],
        "mla_workspace": [
            row("mla", f"mla-workspace-{workspace}", "chunk", b, q, p, workspace=workspace)
            for workspace in (1024, 4096, 65536)
            for b, q, p in (
                (1, 96, 2048), (1, 192, 3072), (2, 96, 2048), (2, 256, 2048),
                (4, 96, 4096), (4, 256, 4096), (8, 96, 2048), (8, 256, 2048),
            )
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resource-audit", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (resource_panels() if args.resource_audit else panels()).items():
        (args.output / f"{name}.json").write_text(
            json.dumps({"rows": rows}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
