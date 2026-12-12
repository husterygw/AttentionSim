"""Extract exposed long running online-update cost from detached CUDA probes."""

from statistics import median

from attention_sim.hardware.loader import digest
from harness.native import sha
from harness.validation.audit_replay import RAW, load


def build():
    path = RAW / "closure/phases.json"
    raw = load(path)

    # Subtract the matched common loop. Hold the 4-CTA run out.
    def costs(probe):
        return {(row["shape"][2], (row["shape"][4] + 1) // 64): row["us"] for row in raw[probe]["rows"]}

    stats, common = costs("decode_stats"), costs("decode_common")

    def slope(c):
        return ((stats[c, 384] - stats[c, 64]) - (common[c, 384] - common[c, 64])) / (384 - 64)

    body = dict(
        probe_sha256=sha(path),
        geometry=32,
        max_ctas=8,
        short_steps=32,
        online_exposed_us=median(slope(c) for c in (1, 8)),
    )
    return dict(body, id=digest(body))
