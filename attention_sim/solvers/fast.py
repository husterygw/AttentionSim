"""Exact span of the fixed two-buffer QK/softmax/PV tile schedule."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1024)
def _span(pipe, online, steps, exposed):
    if steps == 0:
        return 0.0
    half = pipe / 2
    # After QK(0), track tensor completion, previous online completion and
    # earliest statistics release. Each interior iteration has the same edges.
    state = np.array([half, half + online, half + exposed])
    edges = np.array(
        [
            [pipe, half, half],
            [half + online, online, -np.inf],
            [-np.inf, -np.inf, pipe + exposed],
        ]
    )
    remaining = steps - 1
    while remaining:
        if remaining & 1:
            state = (edges + state).max(axis=1)
        remaining >>= 1
        if remaining:
            edges = (edges[:, :, None] + edges[None, :, :]).max(axis=1)
    # The last PV consumes the final online result without issuing another QK.
    return float(state.max()) + half


def flow(setup, pipe, online, steps, trace, exposed=0.0):
    if trace:
        raise ValueError("timeline events require the event solver")
    return setup + _span(pipe, online, steps, exposed), []
