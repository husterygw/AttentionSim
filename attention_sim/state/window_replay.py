"""Request-, share-group- and version-aware bounded SWA replay."""

from attention_sim.problem import integer


def needed_positions(history, query_position, window, resident):
    """History maps token -> required producer epoch; resident maps token -> epoch.

    Input maps belong to a single request and share group. The current query
    position is included only when its state has already been produced.
    """
    integer(query_position, "query_position", 0)
    integer(window, "window")
    first = max(0, query_position + 1 - window)
    required = range(first, query_position + 1)
    if any(t not in history for t in required):
        raise ValueError("bounded replay has no source for a visible token")
    return tuple(t for t in required if resident.get(t) != history[t])
