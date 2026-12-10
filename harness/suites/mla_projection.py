"""Projection-only probes and an independent second module confirmation."""

from attention_sim.hardware.loader import digest
from harness.native import persist
from harness.suites.mla_module import SUITE
from harness.validation.mla_eval import verified

LOCK = SUITE.with_name("projection_confirmation.json")


def build():
    prior = verified(SUITE)

    def key(c):
        return tuple(c[k] for k in ("b", "h", "q", "p"))

    seen = {key(c) for c in prior["rows"]}
    rows = []
    for i in range(25):
        m = (3, 13, 67, 257, 777)[i // 5]
        h = (8, 16, 32, 64, 128)[i % 5]
        for g in ("fp8_block", "nvfp4"):
            c = dict(
                split="projection_primitive",
                phase="context",
                b=1,
                h=h,
                q=m,
                p=0,
                compute="bf16",
                cache="bf16",
                gemm=g,
            )
            if key(c) in seen:
                raise ValueError("calibration overlap")
            rows.append(c)
    seen.update(map(key, rows))
    for phase in ("generation", "context"):
        for i in range(20):
            b = (1, 2, 4, 8, 16)[i % 5]
            h = (8, 16, 32, 64, 128)[(i + i // 5) % 5]
            size = (
                (51, 221, 651, 1189)[i // 5]
                if phase == "context"
                else (37, 313, 2833, 7033)[i // 5]
            )
            for cache, compute in (("bf16", "bf16"), ("fp8", "bf16"), ("fp8", "fp8")):
                if phase == "generation" and compute == "fp8":
                    continue
                for g in ("fp8_block", "nvfp4"):
                    c = dict(
                        split="projection_blind",
                        phase=phase,
                        b=b,
                        h=h,
                        q=size if phase == "context" else 1,
                        p=size - 1 if phase == "generation" else 0,
                        compute=compute,
                        cache=cache,
                        gemm=g,
                    )
                    if key(c) in seen:
                        raise ValueError("test overlap")
                    rows.append(c)
    obj = dict(
        rows=rows,
        first_suite_id=prior["id"],
        protocol="projection launches on isolated native input, calibrated before freezing new end-to-end confirmation",
    )
    return dict(obj, id=digest(obj))


if __name__ == "__main__":
    persist(LOCK, build())
