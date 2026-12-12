"""One source-only order statistic for uncertainty, without changing latency."""

from math import ceil
from statistics import median
import json
from attention_sim.hardware.loader import digest
from harness.validation.evidence import matches_forecast
from harness.native import sha
from harness.validation.v4_weights import LOCK, freeze
from harness.validation.v4_module import RAW


def build():
    f = json.loads(LOCK.read_text())
    file = RAW / "weights_holdout.json"
    raw = json.loads(file.read_text())
    if not matches_forecast(f, freeze()) or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast mismatch")
    errors = []
    for case, observed in zip(f["cases"], raw["rows"], strict=True):
        if digest(case["spec"]) != observed["case"]:
            raise ValueError("shape mismatch")
        errors.append(
            abs(median(observed["samples_us"]) / case["prediction"]["latency_us"] - 1)
        )
    rank = ceil((len(errors) + 1) * 0.9)
    body = dict(
        source=sha(file),
        n=len(errors),
        rank=rank,
        relative_residual=sorted(errors)[rank - 1],
    )
    return dict(body, id=digest(body))
