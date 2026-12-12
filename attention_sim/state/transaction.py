"""Versioned request-local state for speculative decoding and V4.1 layer sharing."""

from dataclasses import dataclass
from attention_sim.problem import integer


@dataclass(frozen=True)
class View:
    # Main and index state have separate producers during Reindex.
    request: str
    group: str
    token: int
    epoch: int
    pool_size: int
    selected: tuple
    index_epoch: int


class StateStore:
    def __init__(self):
        self._history = {}
        self._epoch = 0
        self._indices = {}
        self._candidates = {}

    def begin(self, request, group):
        if not all(isinstance(v, str) and v for v in (request, group)):
            raise ValueError("request and share group must be nonempty strings")
        key = request, group
        base = self._history.get(key, ())
        return Transaction(self, key, base)

    def epoch(self):
        self._epoch += 1
        return self._epoch


class Transaction:
    def __init__(self, store, key, base):
        self.store, self.key, self.base = store, key, base
        self.pending = []
        self.closed = False
        self.versions = {}
        self.candidates = {}

    def _open(self):
        if self.closed:
            raise ValueError("transaction already closed")

    @staticmethod
    def _indices(indices, capacity):
        selected = tuple(indices)
        if any(type(i) is not int or not 0 <= i < capacity for i in selected) or len(
            set(selected)
        ) != len(selected):
            raise ValueError("candidate indices must be distinct visible entries")
        return selected

    def full(self, pool_size, selected):
        self._open()
        size = integer(pool_size, "pool_size", 0)
        seq = self.pending or self.base
        if seq and size < seq[-1].pool_size:
            raise ValueError("committed compressed pool cannot shrink")
        selected = self._indices(selected, size)
        epoch = self.store.epoch()
        view = View(
            *self.key, len(self.base) + len(self.pending), epoch, size, selected, epoch
        )
        self.pending.append(view)
        self.versions[epoch] = view
        return view

    def reuse(self, view):
        self._open()
        known = self.versions.get(view.index_epoch) or self.store._indices.get(
            view.index_epoch
        )
        visible = view.token < len(self.base) or view.index_epoch in self.versions
        if (view.request, view.group) != self.key or not visible or known != view:
            raise ValueError("stale or unrelated cache/index version")
        return view

    def publish_candidates(self, view, blocks, block_size):
        self.reuse(view)
        size = integer(block_size, "candidate block size")
        if view.token < len(self.base) or view.index_epoch != view.epoch:
            raise ValueError("candidate publication requires a pending Full producer")
        key = view.epoch, view.token
        if key in self.candidates:
            raise ValueError("candidate blocks already published for this producer")
        selected = self._indices(blocks, (view.pool_size + size - 1) // size)
        self.candidates[key] = (size, selected)

    def candidate_blocks(self, view):
        self.reuse(view)
        key = view.epoch, view.token
        publication = self.candidates.get(key) or self.store._candidates.get(key)
        if publication is None:
            raise ValueError("no visible candidate blocks for this producer")
        return publication

    def reindex(self, view, indices, *, candidate_view=None):
        self.reuse(view)
        if view.token < len(self.base):
            raise ValueError("reindex requires a pending layer step")
        selected = self._indices(indices, view.pool_size)
        if candidate_view is None:
            valid = set(selected).issubset(view.selected)
        else:
            size, blocks = self.candidate_blocks(candidate_view)
            valid = (
                (candidate_view.epoch, candidate_view.token) == (view.epoch, view.token)
                and all(i // size in blocks for i in selected)
            )
        if not valid:
            raise ValueError(
                "hierarchical selection must stay inside its parent candidates"
            )
        next_view = View(
            *self.key,
            view.token,
            view.epoch,
            view.pool_size,
            selected,
            self.store.epoch(),
        )
        self.pending[view.token - len(self.base)] = next_view
        self.versions[next_view.index_epoch] = next_view
        return next_view

    def commit(self, accepted):
        self._open()
        accepted = integer(accepted, "accepted", 0)
        if accepted > len(self.pending):
            raise ValueError("accepted prefix exceeds draft")
        if self.store._history.get(self.key, ()) != self.base:
            raise ValueError("stale committed prefix")
        result = tuple(self.pending[:accepted])
        self.store._history[self.key] = self.base + result
        end = len(self.base) + accepted
        self.store._indices.update(
            {k: v for k, v in self.versions.items() if v.token < end}
        )
        self.store._candidates.update({k: v for k, v in self.candidates.items() if k[1] < end})
        self.closed = True
        return result

    def rollback(self):
        self._open()
        self.pending.clear()
        self.candidates.clear()
        self.closed = True
