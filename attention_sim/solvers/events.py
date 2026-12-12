"""Lazy event execution for workloads that lower one resident workgroup at a time."""

from heapq import heappop, heappush
from itertools import count
from math import isfinite


def shared_rate(capacity, count, issue_limit=float("inf")):
    """Equal sharing subject to an independent issue ceiling."""
    if not isfinite(capacity) or capacity <= 0 or type(count) is not int or count <= 0 or not issue_limit > 0:
        raise ValueError("invalid sharing capacity, concurrency or issue limit")
    return min(issue_limit, capacity / count)


class EventClock:
    def __init__(self):
        self.time = 0.0
        self._events = []
        self._order = count()

    def after(self, duration, callback):
        heappush(self._events, (self.time + duration, next(self._order), callback))

    def run(self):
        while self._events:
            self.time, _, callback = heappop(self._events)
            callback()
        return self.time


class SharedBytes:
    """Processor sharing in virtual bytes with a per-request issue bound."""

    def __init__(self, clock, capacity, per_request):
        self.clock = clock
        self.capacity = capacity
        self.per_request = per_request
        self._requests = []
        self._order = count()
        self._last = self._served = 0.0
        self._generation = 0
        self.peak_active = 0
        self.busy_us = 0.0

    def _rate(self):
        return shared_rate(self.capacity, len(self._requests), self.per_request)

    def _advance(self):
        elapsed = self.clock.time - self._last
        if self._requests:
            self._served += elapsed * self._rate()
            self.busy_us += elapsed
        self._last = self.clock.time

    def submit(self, amount, callback):
        if not amount:
            self.clock.after(0, callback)
            return
        self._advance()
        heappush(self._requests, (self._served + amount, next(self._order), callback))
        self.peak_active = max(self.peak_active, len(self._requests))
        self._arm()

    def _arm(self):
        self._generation += 1
        if self._requests:
            generation = self._generation
            remaining = max(0.0, self._requests[0][0] - self._served)
            self.clock.after(remaining / self._rate(), lambda: self._finish(generation))

    def _finish(self, generation):
        if generation != self._generation:
            return
        self._advance()
        target, _, callback = heappop(self._requests)
        self._served = target
        self.clock.after(0, callback)
        while self._requests and self._requests[0][0] == target:
            self.clock.after(0, heappop(self._requests)[2])
        self._arm()


def admit_rows(clock, rows, slots, start):
    """Start in grid order and release admission when the row's epilogue finishes."""
    waiting = iter(enumerate(rows))

    def admit():
        item = next(waiting, None)
        if item is not None:
            start(*item, admit)

    for _ in range(slots):
        admit()
    return clock.run()
