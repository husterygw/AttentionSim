"""Pick primitive measurements that constrain the requested hardware services."""

import numpy as np


def order(features, budget):
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or not 1 <= budget <= len(x):
        raise ValueError("invalid primitive design")
    # Scale axes before choosing a design: bytes, waves and launches have
    # different units. The regularizer is numerical and is never a timing fit.
    x = x / np.maximum(abs(x).max(axis=0), np.finfo(float).eps)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norm, np.finfo(float).eps)
    information = np.eye(x.shape[1]) * 1e-8
    selected = []
    for _ in range(budget):
        leverage = (np.linalg.solve(information, x.T).T * x).sum(axis=1)
        leverage[selected] = -np.inf
        index = int(np.argmax(leverage))
        information += np.outer(x[index], x[index])
        selected.append(index)
    return selected


def relative_design(features, observe, budget):
    """Sequential minimax relative variance. Only query already selected timings."""
    raw = np.asarray(features, dtype=float)
    if raw.ndim != 2 or not 4 <= budget <= len(raw) or np.any(~np.isfinite(raw)):
        raise ValueError("invalid adaptive budget or features")
    x = raw / np.maximum(raw.max(axis=0), np.finfo(float).eps)
    # Start with a full-rank four-corner design. Then estimate heteroscedastic
    # relative noise from observed costs and target the worst remaining shape.
    picks = order(raw, 4)
    y = [observe(i) for i in picks]
    while len(picks) < budget:
        from harness.validation.delta import fit

        w = fit(raw[picks], y)
        yhat = np.maximum(raw @ w, min(y) / 2)
        weighted = x / yhat[:, None]
        observed = x[picks] / np.asarray(y)[:, None]
        base = observed.T @ observed
        prior = np.eye(x.shape[1]) * np.finfo(float).eps

        def objective(i):
            information = base + np.outer(weighted[i], weighted[i]) + prior
            variance = (np.linalg.solve(information, weighted.T).T * weighted).sum(
                axis=1
            )
            return max(variance)

        index = min((i for i in range(len(x)) if i not in picks), key=objective)
        picks.append(index)
        y.append(observe(index))
    return picks
