"""Evaluate shared device service at the K3 input/gate fork without layer-time fitting."""

from statistics import median

from attention_sim.hardware.loader import digest, load
from attention_sim.paths.mla.decode import shape_spec
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.mla_confirmation import RAW, ROOT
from harness.validation.mla_eval import verified

LOCK = ROOT / "reports/b200/mla/gated_fork_frozen.json"


def calibration():
    rows = verified(RAW / "gated_hot_projections.json")["rows"]
    samples = []
    for r in rows:
        s = {k: median(v) for k, v in r["us"].items()}
        if "fork" in s:
            a, b = s["input_proj"], s["gate_proj"]
            samples.append((s["fork"] - max(a, b)) / min(a, b))
    return min(1, max(0, median(samples)))


def build():
    obj = dict(
        contention_fraction=calibration(),
        primitive_id=verified(RAW / "gated_hot_projections.json")["id"],
    )
    return dict(obj, id=digest(obj))


def freeze():
    alpha = calibration()
    base = load()
    rows = []
    for h in (12, 24, 48, 96):
        for b, k in (
            (5, 47),
            (19, 1553),
            (53, 437),
            (141, 113),
            (509, 41),
            (512, 17),
            (520, 29),
            (544, 37),
            (592, 43),
            (640, 49),
        ):
            result = predict(dict(shape_spec(b, h, k), boundary="gated_module"))
            if result["status"] != "estimated":
                raise ValueError(result)
            s = result["service_us"]
            t = result["latency_us"]
            candidate = t
            if b < 512:
                weights = 2 * (
                    7168 * (2112 + 2 * h * 128) + 1536 * h * 192 + h * 256 * 512
                )
                # The gate stream can consume cache-resident operands concurrently.
                # Exposed gate DRAM traffic competes with the main stream once the
                # combined footprint no longer fits L2.
                miss = max(0, 1 - base["l2"] / weights)
                candidate += min(s["input_proj"], s["gate_proj"]) * alpha + miss * max(
                    0, s["gate_proj"] - s["input_proj"]
                )
            rows.append(
                dict(
                    shape=[b, h, k],
                    mode=result["projection_mode"],
                    released_us=t,
                    fork_us=candidate,
                )
            )
    obj = dict(
        rows=rows,
        contention_fraction=alpha,
        primitive_id=verified(RAW / "gated_hot_projections.json")["id"],
    )
    persist(LOCK, dict(obj, id=digest(obj)))


def score():
    from collections import defaultdict

    from harness.validation.mla_archive import stats

    lock = verified(LOCK)
    raw = verified(RAW / "gated_fork_confirmation.json")
    if lock["id"] != raw["forecast_id"]:
        raise ValueError("forecast mismatch")
    groups = defaultdict(list)
    for f, r in zip(lock["rows"], raw["rows"], strict=True):
        if f["shape"] != r["shape"]:
            raise ValueError("geometry mismatch")
        for key in ("released_us", "fork_us"):
            groups[f["mode"] + "/" + key].append((f[key], median(r["samples_us"])))
    return dict(
        forecast_id=lock["id"],
        raw_id=raw["id"],
        groups={k: stats(v) for k, v in groups.items()},
    )


if __name__ == "__main__":
    freeze()
