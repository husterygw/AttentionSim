"""Fit the compiled MLA services from independent B200 primitive timing."""

from collections import defaultdict
from itertools import combinations
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.mla_worker_module import (
    decode_features,
    glue_features,
    projection_features,
)
from harness.validation.mla_eval import verified


def fit(pairs):
    design, measurements = zip(*pairs, strict=True)
    y = np.asarray(measurements)
    if np.any(y <= 0) or not np.isfinite(y).all():
        raise ValueError("invalid primitive timing")
    x = np.asarray(design) / y[:, None]
    best = None
    for n in range(1, x.shape[1] + 1):
        for idx in combinations(range(x.shape[1]), n):
            values = np.linalg.lstsq(x[:, idx], np.ones(len(y)), rcond=None)[0]
            if min(values) < 0:
                continue
            cost = np.linalg.norm(x[:, idx] @ values - 1)
            if best is None or cost < best[0]:
                coeffs = np.zeros(x.shape[1])
                coeffs[list(idx)] = values
                best = cost, coeffs.tolist()
    return best[1]


def build(path):
    raw = verified(path)
    if raw["device"] != "NVIDIA B200" or raw["vllm"] != "0.32.0":
        raise ValueError("invalid calibration source")
    glue = defaultdict(list)
    decode = defaultdict(lambda: defaultdict(list))
    projections = defaultdict(list)
    l2 = read_profile("dsa_portable.json")["targets"]["b200"]["l2_bytes"]
    for r in raw["rows"]:
        kind = r["kind"]
        if kind in ("dual_norm", "rope", "prefill_output_copy"):
            glue[kind].append(
                (glue_features(kind, r["tokens"]), median(r["samples_us"]))
            )
        elif (
            kind == "decode"
            and r["page_size"] == 32
            and r["capture_max_length"] == raw["capture_max_length"]
        ):
            for stage, samples in r["stages"].items():
                decode[r["cache"]][stage].append(
                    (
                        decode_features(stage, r["b"], r["length"], r["cache"]),
                        median(samples),
                    )
                )
        elif kind == "projection":
            g, m, n, k = (r[a] for a in ("gemm", "m", "n", "k"))
            projections[g].append(
                (projection_features(g, m, n, k, "b200", l2), median(r["samples_us"]))
            )
        else:
            raise ValueError("expected independent primitive or 32-token decode")
    profile = {
        "schema": 1,
        "capture_max_length": raw["capture_max_length"],
        "device": "b200",
        "runtime": "vllm 0.32.0",
        "raw_id": raw["id"],
        "routes": raw["candidate_routes"],
        "projection": {name: fit(pairs) for name, pairs in sorted(projections.items())},
        "glue": {name: fit(pairs) for name, pairs in sorted(glue.items())},
        "decode": {
            cache: {name: fit(pairs) for name, pairs in sorted(stages.items())}
            for cache, stages in sorted(decode.items())
        },
    }
    return dict(profile, id=digest(profile))
