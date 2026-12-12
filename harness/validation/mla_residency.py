"""Predeclare a fresh 128-head test and isolate launch budget and physical KV placement."""

from attention_sim.hardware.loader import digest
from attention_sim.paths.mla.decode import shape_spec
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.mla_confirmation import ROOT

LOCK = ROOT / "reports/b200/mla/compact_confirmation_frozen.json"


def freeze():
    rows = []
    for idx in range(21):
        b, h, k = (
            (2, 6, 14, 27, 35)[idx % 5],
            128,
            (239, 1493, 3907, 7951)[idx // 5 % 4],
        )
        if idx == 20:
            b, k = 32, 8192
        spec = shape_spec(b, h, k)
        pred = {}
        for dtype in ("bf16", "fp8"):
            pred[dtype] = {}
            for sm in (32, 148):
                c = predict(
                    dict(spec, kv_dtype=dtype, service_model="compact"), sm_budget=sm
                )
                pred[dtype][str(sm)] = dict(
                    core=c["core_us"], services=c["service_us"], schedule=c["schedule"]
                )
        rows.append(
            dict(
                shape=[b, h, k],
                split="blind" if idx < 20 else "historical",
                forecast=pred,
            )
        )
    obj = dict(
        rows=rows,
        profile_id=c["compact_profile_id"],
        protocol="private pages, 20 new H128 geometries; diagnostic B32 KV8192 toggles private/shared history, preserving values, and 32/148 launcher SM budget",
    )
    persist(LOCK, dict(obj, id=digest(obj)))


if __name__ == "__main__":
    freeze()
