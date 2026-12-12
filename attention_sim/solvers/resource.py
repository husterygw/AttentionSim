"""Deterministic reference scheduler for fixed services and shared rates."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush

from attention_sim.ir.resource import StateRef, validate
from attention_sim.solvers.events import shared_rate


class NoProgressError(RuntimeError):
    def __init__(self, wait_graph):
        self.wait_graph = wait_graph
        super().__init__(f"resource execution cannot progress: {wait_graph}")


@dataclass(frozen=True)
class Interval:
    start_us: float
    end_us: float
    waited_for: tuple[str, ...]


@dataclass(frozen=True)
class RateSlice:
    operation: str
    start_us: float
    end_us: float
    rate_per_us: float


@dataclass(frozen=True)
class Execution:
    makespan_us: float
    intervals: dict[str, Interval]
    rate_slices: tuple[RateSlice, ...]
    peak_slots: dict[str, int]
    committed: tuple[StateRef, ...] = ()
    rolled_back: tuple[StateRef, ...] = ()


def solve(plan, *, trace=False):
    validate(plan)
    resources = {resource.id: resource for resource in plan.resources}
    groups = {group.id: group for group in plan.workgroups}
    ops = {op.id: op for op in plan.ops}
    order = {op.id: index for index, op in enumerate(plan.ops)}
    successors = defaultdict(list)
    unresolved = {}
    future = []
    for op in plan.ops:
        unresolved[op.id] = len(op.deps)
        for dep in op.deps:
            successors[dep].append(op.id)
        if not op.deps:
            heappush(future, (op.earliest_us, order[op.id], op.id))

    now = 0.0
    pending = set()
    active_fixed = {}
    active_shared = {}
    started = {}
    intervals = {}
    rate_slices = []
    waits = defaultdict(set)
    admitted = set()
    group_ops_left = Counter(op.workgroup for op in plan.ops)
    held = {}
    used = Counter()
    peak = Counter()

    def acquire(claims):
        for claim in claims:
            held[claim.id] = claim
            used[claim.resource] += claim.slots
            peak[claim.resource] = max(peak[claim.resource], used[claim.resource])

    def release(claim_id):
        claim = held.pop(claim_id)
        used[claim.resource] -= claim.slots

    while len(intervals) < len(ops):
        while future and future[0][0] <= now:
            pending.add(heappop(future)[2])
        blocked = {}
        for op_id in sorted(pending, key=order.__getitem__):
            op = ops[op_id]
            resource = resources[op.demand.resource]
            group = groups[op.workgroup]
            claims = op.acquire
            if group.id not in admitted:
                claims = group.admission + claims
            needed = Counter()
            for claim in claims:
                needed[claim.resource] += claim.slots
            if resource.rate_per_us is None:
                needed[resource.id] += 1
            blockers = tuple(
                key for key, slots in needed.items()
                if used[key] + slots > resources[key].capacity
            )
            if blockers:
                blocked[op_id] = blockers
                waits[op_id].update(blockers)
                continue
            acquire(claims)
            admitted.add(group.id)
            started[op_id] = now
            pending.remove(op_id)
            if resource.rate_per_us is None:
                used[resource.id] += 1
                peak[resource.id] = max(peak[resource.id], used[resource.id])
                active_fixed[op_id] = now + op.demand.quantity
            else:
                active_shared[op_id] = op.demand.quantity

        active_counts = Counter(ops[key].demand.resource for key in active_shared)
        rates = {
            key: shared_rate(resources[ops[key].demand.resource].rate_per_us,
                             active_counts[ops[key].demand.resource])
            for key in active_shared
        }
        shared_ends = {
            key: now + work / rates[key] for key, work in active_shared.items()
        }
        next_events = list(active_fixed.values()) + list(shared_ends.values())
        if future:
            next_events.append(future[0][0])
        if not next_events:
            raise NoProgressError({
                "blocked_operations": {
                    key: sorted(blockers) for key, blockers in blocked.items()
                },
                "held_claims": {key: claim.resource for key, claim in held.items()},
                "pending_dependencies": {
                    key: [dep for dep in op.deps if dep not in intervals]
                    for key, op in ops.items() if unresolved[key]
                },
            })

        next_time = min(next_events)
        elapsed = next_time - now
        completed = [key for key, end in active_fixed.items() if end == next_time]
        for key, rate in rates.items():
            if trace and elapsed:
                rate_slices.append(RateSlice(key, now, next_time, rate))
            active_shared[key] = max(0.0, active_shared[key] - elapsed * rate)
            if shared_ends[key] == next_time or active_shared[key] == 0:
                completed.append(key)
        now = next_time

        for key in sorted(completed, key=order.__getitem__):
            op = ops[key]
            if key in active_fixed:
                del active_fixed[key]
                used[op.demand.resource] -= 1
            else:
                del active_shared[key]
            intervals[key] = Interval(started[key], now, tuple(sorted(waits.pop(key, ()))))
            for claim_id in op.release:
                release(claim_id)
            group_ops_left[op.workgroup] -= 1
            if group_ops_left[op.workgroup] == 0:
                for claim in groups[op.workgroup].admission:
                    release(claim.id)
            for successor in successors[key]:
                unresolved[successor] -= 1
                if unresolved[successor] == 0:
                    heappush(future, (max(now, ops[successor].earliest_us),
                                      order[successor], successor))

    return Execution(now, intervals, tuple(rate_slices), dict(peak),
                     tuple(ref for op in plan.ops for ref in op.commits),
                     tuple(ref for op in plan.ops for ref in op.rollbacks))
