"""Deterministic AB18 inputs. Each intervention changes the selection, order or page map."""

from math import ceil
import numpy as np


def access(batch, length, count, pattern, order, layout, seed):
    pages = ceil(length / 64)
    rng = np.random.default_rng(seed)
    base = np.arange(batch * pages)
    table = (
        np.random.default_rng(seed + 701).permutation(base)
        if layout == "permuted"
        else base
    ).reshape(batch, pages)
    rows = []
    for _ in range(batch):
        if pattern == "recent":
            row = np.arange(length - count, length)
        elif pattern == "cluster":
            # Eight consecutive rows per cluster with randomly scattered clusters.
            blocks = rng.choice(length // 8, ceil(count / 8), replace=False)
            row = (blocks[:, None] * 8 + np.arange(8)).ravel()[:count]
        elif pattern == "random":
            row = rng.choice(length, count, replace=False)
        else:
            raise ValueError(pattern)
        rows.append(np.sort(row))
    if order == "shuffled":
        shuffle = np.random.default_rng(seed + 333)
        rows = [shuffle.permutation(row) for row in rows]
    return table.tolist(), [row.tolist() for row in rows]


def problem(heads, length, table, rows):
    return dict(
        family="dsa",
        boundary="sparse_core",
        q_heads=heads,
        requests=[
            dict(
                id=str(i),
                past_tokens=length - 1,
                query_tokens=1,
                page_table=pages,
                selected_ids=ids,
            )
            for i, (pages, ids) in enumerate(zip(table, rows, strict=True))
        ],
    )
