"""Per-query ownership and exact distributed sparse-selection semantics."""

from math import isfinite
from attention_sim.paths.parallel.cp import owned_keys


def local_intervals(past, query, window, ranks, interleave):
    if (
        min(query, ranks, interleave) < 1
        or past < 0
        or (window is not None and window < 1)
    ):
        raise ValueError("invalid rank geometry")
    return [
        [
            owned_keys(
                max(0, past + j + 1 - window) if window else 0,
                past + j + 1,
                rank,
                ranks,
                interleave,
            )
            for rank in range(ranks)
        ]
        for j in range(query)
    ]


def global_topk(shards, k):
    """Disjoint global IDs, descending score then ascending ID to break ties."""
    if type(k) is not int or k <= 0:
        raise ValueError("topk must be a positive integer")
    seen = set()
    candidates = []
    for shard in shards:
        local = []
        for token, score in shard:
            if (
                type(token) is not int
                or token < 0
                or token in seen
                or not isfinite(score)
            ):
                raise ValueError("invalid or duplicate global candidate")
            seen.add(token)
            local.append((-score, token))
        candidates.extend(sorted(local)[:k])
    return [token for _, token in sorted(candidates)[:k]]
