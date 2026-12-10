"""Freeze services of isolated prefill module kernels; timings are in microseconds."""

from collections import defaultdict
from statistics import median

from attention_sim.hardware.loader import digest, load
from harness.validation.mla_eval import verified


def build(raw):
    raw = verified(raw)
    points = defaultdict(lambda: defaultdict(list))
    for row in raw["rows"]:
        b, n = row["shape"]
        for name, samples in row["stages_us"].items():
            # Strided BMM selects a different library path for unaligned token strides.
            if name in ("q_absorb", "v_up") and (b * n) % 8 and b * n >= 2048:
                name += "_unaligned"
            points[name][b * n].append(median(samples))
    curves = {
        s: {str(t): median(obs) for t, obs in sorted(grid.items())}
        for s, grid in points.items()
    }
    overlap = {}
    for mode in ("eager", "full"):
        for group in ("short", "long"):
            obs = [
                r
                for r in raw["overlap"]
                if r["mode"] == mode and (r["shape"][1] <= 1024) == (group == "short")
            ]
            overlap[f"{mode}/{group}"] = median(
                r["overlap_us"] / r["shorter_us"]
                if r["streams"][0] != r["streams"][1]
                else 0.0
                for r in obs
            )
    p = dict(
        kind="dsa_bf16_prefill_module",
        raw_id=raw["id"],
        base_id=load()["id"],
        operators=curves,
        overlap_fraction=overlap,
    )
    return dict(p, id=digest(p))
