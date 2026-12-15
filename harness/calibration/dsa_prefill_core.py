"""Freeze first-prompt DSA mapping, sparse FlashMLA, mask and FA4 service curves."""

from statistics import median
from attention_sim.hardware.loader import digest, load
from harness.validation.mla_eval import verified


def build(raw):
    raw = verified(raw)
    workers = {}
    for r in raw["rows"]:
        b, n = r["batch"], r["length"]
        route = r["route"]
        grid = workers.setdefault(
            "masked" if route == "masked_mha" else ("short" if n <= 1024 else "long"),
            {},
        )
        for pattern, p in r["patterns"].items():
            metrics = grid.setdefault(pattern, {})
            times = {key: median(samples) for key, samples in p["stages"].items()}
            for key, value in dict(times, linked=median(p["linked"]), locality=p["locality"]).items():
                metrics.setdefault(key, {}).setdefault(str(b), {})[str(n)] = value
    doc = dict(
        kind="dsa_bf16_prefill_core",
        base_id=load()["id"],
        raw_id=raw["id"],
        workers=workers,
    )
    return dict(doc, id=digest(doc))


def compact(raw):
    """Estimate one-wave fill and steady rates from detached kernels only."""
    from attention_sim.paths.dsa.prefill_core import wave_work
    from harness.calibration.worker_mla_expanded import fit

    data = verified(raw)
    hw = load()
    sm = hw["sm"]
    attention = []
    mapping = []
    for row in data["rows"]:
        if row["route"] != "sparse_mqa":
            continue
        b, n = row["batch"], row["length"]
        for probe in row["patterns"].values():
            stages = probe["stages"]
            attention.append(((1.0, *wave_work(b, n, sm)), median(stages["attention"])))
            mapping.append((b * n - 1, median(stages["mapping"])))
    # A remap CTA serves one row. Estimate setup from a single SM wave,
    # then fit exposed time per additional row over the entire panel.
    setup = median(t for x, t in mapping if x < sm)
    slope = sum(x * (t - setup) for x, t in mapping) / sum(x * x for x, _ in mapping)
    doc = dict(probe=data["id"], base_id=hw["id"], mapping=[setup, slope], attention=fit(attention))
    return dict(doc, id=digest(doc))


def masked(path):
    old = build(path)
    body = {k: old[k] for k in ("kind", "base_id", "raw_id")}
    striped = old["workers"]["masked"]["striped"]
    body["workers"] = {"masked": {"striped": {k: v for k, v in striped.items() if k != "locality"}}}
    return dict(body, id=digest(body))
