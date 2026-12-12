"""Physical row order for gather4. Each instruction consumes four consecutive slots."""

import numpy as np

ORDERINGS = ("ordered", "grouped", "shuffled")
LANES = 4


def reorder(selected, ordering, rng):
    if ordering == "ordered":
        return selected
    if ordering == "shuffled":
        return rng.permuted(selected, axis=1)
    if ordering != "grouped":
        raise ValueError(f"unknown gather4 ordering: {ordering}")
    rows, width = selected.shape
    extent = width // LANES * LANES
    groups = selected[:, :extent].reshape(rows, -1, LANES)
    order = rng.random(groups.shape[:2]).argsort(axis=1)
    reordered = np.take_along_axis(groups, order[:, :, None], axis=1).reshape(rows, extent)
    return np.concatenate((reordered, selected[:, extent:]), axis=1)


def locality(ids):
    """Return the fraction of split instructions and distant producer steps.

    A split instruction selects rows spanning more than four contiguous rows.
    A producer step advances from one instruction to the next in index order.
    The native vector grouping is preserved on partially valid tail tiles.
    """
    if len(ids) <= 1:
        return 0., 0.
    complete, tail = divmod(len(ids), LANES)
    groups = ids[:complete * LANES].reshape(-1, LANES)
    split = np.count_nonzero(np.ptp(groups, axis=1) >= LANES)
    if tail > 1:
        split += int(np.ptp(ids[-tail:]) >= LANES)
    anchors = ids[::LANES]
    steps = np.count_nonzero(np.abs(np.diff(anchors)) > LANES)
    return split / len(anchors), steps / max(1, len(anchors) - 1)
