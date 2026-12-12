"""Physical work, service and capacity contracts for the reference solver."""

from collections import Counter
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from math import isfinite


@dataclass(frozen=True)
class StateRef:
    tensor: str
    allocation: str
    version: int = 0


@dataclass(frozen=True)
class AccessDemand:
    ref: StateRef
    mode: str
    start_row: int
    stop_row: int
    bytes: int


@dataclass(frozen=True)
class WorkAmount:
    valid_pairs: int
    issued_pairs: int
    logical_flops: int
    issued_flops: int
    kv_requested_bytes: int
    unique_kv_bytes: int | None


@dataclass(frozen=True)
class Resource:
    id: str
    unit: str
    capacity: int = 1
    rate_per_us: float | None = None


@dataclass(frozen=True)
class ResourceDemand:
    resource: str
    quantity: float
    unit: str


@dataclass(frozen=True)
class Claim:
    id: str
    resource: str
    slots: int = 1


@dataclass(frozen=True)
class Workgroup:
    id: str
    kind: str
    admission: tuple[Claim, ...] = ()


@dataclass(frozen=True)
class PhysicalOp:
    id: str
    label: str
    workgroup: str
    demand: ResourceDemand
    deps: tuple[str, ...] = ()
    earliest_us: float = 0.0
    acquire: tuple[Claim, ...] = ()
    release: tuple[str, ...] = ()
    accesses: tuple[AccessDemand, ...] = ()
    commits: tuple[StateRef, ...] = ()
    rollbacks: tuple[StateRef, ...] = ()


@dataclass(frozen=True)
class KernelPlan:
    recipe: str
    resources: tuple[Resource, ...]
    workgroups: tuple[Workgroup, ...]
    ops: tuple[PhysicalOp, ...]
    prepared_state: tuple[StateRef, ...] = ()


def _by_id(items, kind):
    index = {item.id: item for item in items}
    if len(index) != len(items) or "" in index:
        raise ValueError(f"empty or duplicate {kind} ID")
    return index


def validate(plan):
    resources = _by_id(plan.resources, "resource")
    groups = _by_id(plan.workgroups, "workgroup")
    ops = _by_id(plan.ops, "operation")
    prepared = set(plan.prepared_state)
    writers, decisions = {}, {}
    for resource in resources.values():
        if type(resource.capacity) is not int or resource.capacity <= 0:
            raise ValueError(f"invalid capacity for {resource.id}")
        if resource.rate_per_us is not None:
            if (
                resource.unit in ("slot", "us")
                or resource.capacity != 1
                or not isfinite(resource.rate_per_us)
                or resource.rate_per_us <= 0
            ):
                raise ValueError(f"invalid shared rate for {resource.id}")
        elif resource.unit not in ("slot", "us"):
            raise ValueError(f"missing service rate for {resource.id}")

    claims = {}
    released = {}

    def register(claim, owner):
        resource = resources.get(claim.resource)
        if (
            not claim.id
            or claim.id in claims
            or resource is None
            or resource.unit != "slot"
            or type(claim.slots) is not int
            or not 0 < claim.slots <= resource.capacity
        ):
            raise ValueError(f"invalid or over-capacity claim {claim.id}")
        claims[claim.id] = owner

    def check_capacity(claims, owner):
        requested = Counter()
        for claim in claims:
            requested[claim.resource] += claim.slots
        if any(slots > resources[key].capacity for key, slots in requested.items()):
            raise ValueError(f"combined claims exceed capacity in {owner}")

    for group in groups.values():
        for claim in group.admission:
            register(claim, None)
        check_capacity(group.admission, group.id)
    for op in ops.values():
        if op.workgroup not in groups or any(dep not in ops for dep in op.deps):
            raise ValueError(f"unknown workgroup or dependency in {op.id}")
        if len(set(op.deps)) != len(op.deps):
            raise ValueError(f"duplicate dependency in {op.id}")
        demand = op.demand
        resource = resources.get(demand.resource)
        if (
            resource is None
            or resource.unit == "slot"
            or resource.unit != demand.unit
            or not isfinite(demand.quantity)
            or demand.quantity < 0
        ):
            raise ValueError(f"invalid service demand in {op.id}")
        if not isfinite(op.earliest_us) or op.earliest_us < 0:
            raise ValueError(f"invalid release time in {op.id}")
        for access in op.accesses:
            if (
                access.mode not in ("read", "write")
                or not access.ref.tensor
                or not access.ref.allocation
                or any(type(value) is not int for value in (access.start_row, access.stop_row, access.bytes))
                or not 0 <= access.start_row < access.stop_row
                or access.bytes <= 0
            ):
                raise ValueError(f"invalid access in {op.id}")
            if access.mode == "write":
                if access.ref in writers or access.ref in prepared or access.ref.version == 0:
                    raise ValueError(f"duplicate or unversioned state write in {op.id}")
                writers[access.ref] = op.id, access
        for ref in op.commits + op.rollbacks:
            if ref in decisions:
                raise ValueError(f"duplicate state decision in {op.id}")
            decisions[ref] = op.id
        for claim in op.acquire:
            register(claim, op.id)
        if op.acquire:
            check_capacity(groups[op.workgroup].admission + op.acquire, op.id)
        for claim_id in op.release:
            if claim_id in released:
                raise ValueError(f"duplicate release of {claim_id}")
            released[claim_id] = op.id

    try:
        order = tuple(TopologicalSorter({op.id: op.deps for op in plan.ops}).static_order())
    except CycleError as error:
        raise ValueError("cyclic operation dependencies") from error
    if writers.keys() != decisions.keys():
        raise ValueError("each state write requires exactly one commit or rollback")
    if any(
        not ref.tensor or not ref.allocation or type(ref.version) is not int or ref.version < 0
        for ref in prepared | writers.keys()
    ):
        raise ValueError("invalid state version")
    if writers:
        _validate_versions(ops, order, prepared, writers, decisions)
    elif any(a.ref not in prepared for op in plan.ops for a in op.accesses):
        raise ValueError("invalid access to unprepared state")
    if set(released) != {key for key, owner in claims.items() if owner is not None}:
        raise ValueError("each operation claim needs exactly one explicit release")
    for claim_id, end in released.items():
        start = claims[claim_id]
        # Follow the dependency graph only as far as needed to find the acquire.
        pending = [end]
        seen = set()
        while pending:
            current = pending.pop()
            if current == start:
                break
            if current not in seen:
                seen.add(current)
                pending.extend(ops[current].deps)
        else:
            raise ValueError(f"release can precede acquire of {claim_id}")


def _validate_versions(ops, order, prepared, writers, decisions):
    """Writes are private, immutable row ranges until explicitly published."""
    ancestors = {}
    for key in order:
        op = ops[key]
        prior = ancestors[key] = set(op.deps)
        for dep in op.deps:
            prior.update(ancestors[dep])
        for ref in op.commits + op.rollbacks:
            if writers[ref][0] not in prior:
                raise ValueError("state decision can precede write")
        for access in op.accesses:
            ref = access.ref
            if access.mode == "write":
                for older, decision in decisions.items():
                    if (
                        (older.tensor, older.allocation) == (ref.tensor, ref.allocation)
                        and older.version < ref.version
                        and decision not in prior
                    ):
                        raise ValueError("unordered state versions")
                if any(
                    (old.tensor, old.allocation) == (ref.tensor, ref.allocation)
                    and old.version >= ref.version
                    for old in prepared
                ):
                    raise ValueError("state version must advance")
            elif ref not in prepared:
                decision = decisions.get(ref)
                if decision not in prior or ref not in ops[decision].commits:
                    raise ValueError("read before commit or after rollback")
                _, write = writers[ref]
                if not (
                    write.start_row <= access.start_row < access.stop_row <= write.stop_row
                    and access.bytes <= write.bytes
                ):
                    raise ValueError("read outside committed rows")
