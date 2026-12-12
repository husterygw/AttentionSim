"""Shared cache residency and outstanding fills for attention kernels."""

from collections import OrderedDict


class RegionCache:
    """Prepared K/V regions with a shared approximate byte-capacity LRU."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.resident = OrderedDict()
        self.bytes = 0

        self.pending = {}
        self.dirty = set()
        self.writeback_bytes = self.merged_reads = 0

    def request(self, key, size):
        """Reserve one fill. Other users of a pending key wait for complete()."""
        if size <= 0 or self.resident.get(key, self.pending.get(key, size)) != size:
            raise ValueError("inconsistent physical region size")
        if key in self.resident:
            self.resident.move_to_end(key)
            return 0
        if key in self.pending:
            self.merged_reads += 1
            return 0
        self.pending[key] = size
        return size

    def complete(self, key):
        size = self.pending.pop(key)
        while self.resident and self.bytes + size > self.capacity:
            old, evicted = self.resident.popitem(last=False)
            self.bytes -= evicted
            if old in self.dirty:
                self.writeback_bytes += evicted
                self.dirty.remove(old)
        if size <= self.capacity:
            self.resident[key] = size
            self.bytes += size

    def write(self, key, size):
        if key in self.pending:
            raise ValueError("write races an outstanding fill")
        self.read(key, size)
        if key in self.resident:
            self.dirty.add(key)
        else:
            self.writeback_bytes += size

    def read(self, key, size):
        if key in self.pending:
            raise ValueError("synchronous read requires completed fill")
        amount = self.request(key, size)
        if amount:
            self.complete(key)
        return amount
