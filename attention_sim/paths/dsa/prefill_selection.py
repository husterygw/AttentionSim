"""Causal, request-local DSA selections and physical access-order statistics."""

from math import ceil
import numpy as np


def synthetic(n, rng, pattern="striped"):
    width = min(2048, n)
    ids = np.full((n, width), -1, dtype=np.int16)
    for i in range(n):
        k = min(i + 1, width)
        if pattern == "ordered":
            row = np.arange(i + 1 - k, i + 1)
        elif pattern == "random":
            row = rng.permutation(i + 1)[:k]
        elif pattern == "striped":
            if i < width:
                row = np.arange(k)
            else:
                # Model the four interleaved lanes visible in the native Top-K output.
                row = np.sort(rng.choice(i + 1, k, replace=False))
                row = row[np.argsort(row % 4, kind="stable")]
        else:
            raise ValueError("unknown selection pattern")
        ids[i, :k] = row
    return ids


def locality(n, ids, table):
    """Count adjacent valid pairs within eight physical token slots in native order."""
    try:
        packed = np.asarray(ids)
    except ValueError:  # API also accepts one unpadded list per query.
        packed = None
    if packed is None or packed.ndim != 2:
        if len(ids) != n:
            raise ValueError("expected one selection per query")
        packed = np.full((n, min(n, 2048)), -1, np.int64)
        for i, row in enumerate(ids):
            row = np.asarray(row)
            if (
                row.ndim != 1
                or row.dtype.kind not in "iu"
                or len(row) != min(i + 1, 2048)
            ):
                raise ValueError("invalid per-query selection")
            if np.any(row > i) or np.any(row < 0):
                raise ValueError("noncausal selection")
            packed[i, : len(row)] = row
    if (
        packed.shape[0] != n
        or not min(n, 2048) <= packed.shape[1] <= 2048
        or packed.dtype.kind not in "iu"
    ):
        raise ValueError("invalid selection dimensions or dtype")
    count = 0
    cols = np.arange(packed.shape[1])
    for start in range(0, n, 128):
        a = packed[start : start + 128]
        end = np.arange(start, start + len(a))[:, None]
        valid = cols < np.minimum(end + 1, 2048)
        if np.any(a[valid] < 0) or np.any(a[~valid] != -1) or np.any((a > end) & valid):
            raise ValueError("missing, noncausal or misplaced selection")
        ordered = np.sort(a, axis=1)
        if np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)):
            raise ValueError("duplicate logical ID")
        idx = np.maximum(a, 0).astype(np.int32)
        slots = table[idx // 64].astype(np.int64) * 64 + idx % 64
        count += int(
            np.count_nonzero((np.abs(np.diff(slots, axis=1)) <= 8) & valid[:, 1:])
        )
    return count


def access(b, n, requests):
    pages = ceil(n / 64)
    tables = [np.asarray(r["page_table"]) for r in requests]
    for t in tables:
        if (
            t.shape != (pages,)
            or t.dtype.kind not in "iu"
            or np.any(t < 0)
            or np.any(t >= 2**31 // 64)
        ):
            raise ValueError("invalid physical page table")
    if np.unique(np.concatenate(tables)).size != b * pages:
        raise ValueError("expected private physical pages")
    close = sum(
        locality(n, request["selected_ids"], table)
        for request, table in zip(requests, tables)
    )
    k = min(n, 2048)
    pairs = b * (k * (k + 1) // 2 + (n - k) * k)
    return close / (pairs - b * n)
