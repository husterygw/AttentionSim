"""Predeclared TP1 DeepSeek-V3 module cohorts. Length is visible KV for generation."""

from attention_sim.hardware.loader import digest
from harness.native import persist
from harness.validation.mla_confirmation import LOCK, ROOT, historical_inputs

SUITE = ROOT / "configs/suites/mla/module.json"


def build():
    rows = []
    for m, h in (
        (2, 8),
        (11, 32),
        (49, 128),
        (181, 8),
        (389, 64),
        (769, 32),
        (1537, 128),
        (2305, 16),
    ):
        rows.append(
            dict(
                split="primitive",
                phase="context",
                b=1,
                h=h,
                q=m,
                p=0,
                compute="bf16",
                cache="bf16",
                gemm="bf16",
            )
        )
    known = set()

    def walk(x):
        if isinstance(x, list):
            if len(x) in (3, 4) and all(type(v) is int for v in x):
                known.add(tuple(x))
            else:
                for v in x:
                    walk(v)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)

    import json

    for f in [*historical_inputs(), LOCK]:
        if f != SUITE and not f.name.startswith("confirm_"):
            walk(json.loads(f.read_text()))
    for phase in ("context", "generation"):
        for i in range(22):
            b = (1, 2, 4, 8, 16)[i % 5]
            h = (8, 16, 32, 64, 128)[(i // 5 + i) % 5]
            size = (
                (35, 129, 513, 1025)[i // 5 % 4]
                if phase == "context"
                else (23, 193, 2003, 8053)[i // 5 % 4]
            )
            split = "blind" if i < 20 else "archive_anchor"
            if split == "archive_anchor":
                b, h, size = (1, 128, 128) if i == 20 else (4, 64, 512)
            else:

                def occupied(n):
                    return (
                        (b, h, n) in known
                        or (b, h, 0, n) in known
                        or (phase, b, h, n) in known
                    )

                while occupied(size):
                    size += 1
                known.add((phase, b, h, size))
            for cache, compute in (("bf16", "bf16"), ("fp8", "bf16"), ("fp8", "fp8")):
                if phase == "generation" and compute == "fp8":
                    continue
                for gemm in ("bf16", "fp8_block", "nvfp4"):
                    rows.append(
                        dict(
                            split=split,
                            phase=phase,
                            b=b,
                            h=h,
                            q=size if phase == "context" else 1,
                            p=0 if phase == "context" else size - 1,
                            compute=compute,
                            cache=cache,
                            gemm=gemm,
                        )
                    )
    obj = dict(
        rows=rows,
        metric="absolute percentage error, strict P50<15 and P90<30 per precision/phase; >=10% observed intervention, direction>=85%",
        protocol="vllm 0.24.0, TP1 DeepSeek-V3, actual collector graph; archive_anchor rows are diagnostic only",
    )
    return dict(obj, id=digest(obj))


if __name__ == "__main__":
    persist(SUITE, build())
