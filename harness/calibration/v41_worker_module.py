"""Shared V4.1 request geometry and primitive fit."""

import numpy as np

from harness.calibration.dsa_indexer_resource import nonnegative_fit

ROLE = dict(
    swa=(0, "swa"),
    c1_full=(1, "full"),
    c1_reindex=(1, "reindex"),
    c1_reuse=(1, "reuse"),
    c2_full=(2, "full"),
    c2_reuse=(2, "reuse"),
)


def spec(role, past):
    ratio, mode = ROLE[role]
    return dict(
        family="deepseek_v41",
        phase="decode",
        execution="vllm_worker",
        boundary="module",
        compress_ratio=ratio,
        mode=mode,
        requests=[dict(id=str(i), past_tokens=n) for i, n in enumerate(past)],
    )


def fit(x, y):
    return nonnegative_fit(np.asarray(x), np.asarray(y))
