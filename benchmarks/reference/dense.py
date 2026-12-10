"""CPU oracle and independently tiled online recurrence (FP64)."""

import numpy as np


def merge(left, right):
    m, l, u = left
    n, k, v = right
    if not l:
        return right
    if not k:
        return left
    z = max(m, n)
    a, b = np.exp(m - z), np.exp(n - z)
    return z, a * l + b * k, a * u + b * v


def evaluate(q, k, v, past, window=None, block=None, splits=1):
    nq, h, d = q.shape
    out = np.empty((nq, h, v.shape[-1]), dtype=np.float64)
    for i in range(nq):
        end = past + i + 1
        lo = max(0, end - window) if window else 0
        for j in range(h):
            g = j // (h // k.shape[1])
            logits = k[lo:end, g].astype(float) @ q[i, j].astype(float) / np.sqrt(d)
            values = v[lo:end, g].astype(float)
            if block is None:
                weights = np.exp(logits - logits.max())
                out[i, j] = weights @ values / weights.sum()
                continue
            empty = (-np.inf, 0, np.zeros(v.shape[-1]))
            total = empty
            for ids in np.array_split(np.arange(len(logits)), splits):
                state = empty
                for start in range(0, len(ids), block):
                    part = ids[start : start + block]
                    maximum = logits[part].max()
                    weights = np.exp(logits[part] - maximum)
                    state = merge(
                        state, (maximum, weights.sum(), weights @ values[part])
                    )
                total = merge(total, state)
            out[i, j] = total[2] / total[1]
    return out
