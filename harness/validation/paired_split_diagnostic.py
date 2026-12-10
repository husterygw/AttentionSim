"""Describe paired primitive contrasts, preserving repeat-level differences."""

from statistics import median
from collections import defaultdict
import numpy as np
from attention_sim.hardware.loader import load
from attention_sim.microarch.service_curve import curve
from harness.calibration.paired_split_probe import samples, data
from harness.native import persist, sha
from harness.validation.decode_io_eval import read


def summary(v):
    p = np.percentile(v, [10, 50, 90])
    return dict(p10=float(p[0]), median=float(p[1]), p90=float(p[2]))


def diagnostic(raw, cal, out):
    measurements = samples(raw)
    profile = read(cal)
    if profile["meta_sha256"] != sha(str(raw) + ".json"):
        raise ValueError("probe provenance mismatch")
    r2, r4 = (measurements[32, 1, 8, 2048, 117, s] for s in (2, 4))
    contrasts = defaultdict(list)
    for rep in range(7):
        a, b = r2[rep], r4[rep]
        for mode in ("empty", "setup", "read", "joint"):
            contrasts[mode].append(b[mode] - a[mode])
        for label, fn in [
            ("setup_net", lambda x: x["setup"] - x["empty"]),
            ("exposed_read", lambda x: x["joint"] - x["setup"]),
            ("overlap", lambda x: x["read"] + x["setup"] - x["empty"] - x["joint"]),
        ]:
            contrasts[label].append(fn(b) - fn(a))
    merger = defaultdict(list)
    for r in data(str(raw) + ".merge.gz"):
        if (int(r["groups"]), int(r["heads"])) == (32, 8):
            merger[int(r["splits"])].append(
                float(r["merge_us"]) - float(r["control_us"])
            )
    merge_delta = median(merger[4]) - median(merger[2])
    targets = []
    for g, h, s in [(64, 16, 2), (32, 32, 4)]:
        table = profile["cells"][f"{g}/{h}/{s}"]
        strata = defaultdict(list)
        for (groups, kv, heads, n, seed, splits), reps in measurements.items():
            if (groups, heads, splits) != (g, h, s):
                continue
            time = median(v["joint"] - v["setup"] for v in reps.values())
            if (seed, kv) in [(593, 1), (117, 4), (607, 4)] and time > 0:
                strata[f"kv{kv}_seed{seed}"].append(
                    abs(curve(table["exposed_page_us"], n) / time - 1) * 100
                )
        targets.append(
            dict(
                groups=g,
                q_tile=h,
                splits=s,
                eligible=table["eligible"],
                independent_p50=table["test_p50"],
                independent_p90=table["test_p90"],
                l2_cross_tokens=round(load()["l2"] / (512 * g)),
                controls={k: summary(v) for k, v in strata.items()},
            )
        )
    persist(
        out,
        dict(
            raw_sha256=sha(raw),
            id=profile["id"],
            shape=[32, 8, 1, 1, 2047],
            delta_us={k: summary(v) for k, v in contrasts.items()},
            dsm_delta_us=merge_delta,
            joint_plus_dsm_delta_us=median(contrasts["joint"]) + merge_delta,
            targets=targets,
        ),
    )


if __name__ == "__main__":
    import sys

    diagnostic(*sys.argv[1:])
