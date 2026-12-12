from dataclasses import replace

import pytest

from attention_sim.microarch.dsa_prefill_resource import fused, profiles
from attention_sim.problem import from_shape
from attention_sim import Options, predict
from attention_sim.paths.dsa.geometry import inspect_dsa_core
from attention_sim.ir.resource import AccessDemand, Claim, KernelPlan, PhysicalOp, Resource, ResourceDemand, StateRef, Workgroup
from attention_sim.solvers.resource import NoProgressError, solve


def operation(key, resource, work, *, unit="us", group="default", **kwargs):
    return PhysicalOp(key, key, group, ResourceDemand(resource, work, unit), **kwargs)


def plan(resources, *ops, groups=(Workgroup("default", "cta"),)):
    return KernelPlan("test", resources, groups, ops)


def test_single_resource_default():
    spec = from_shape([1, 32, 8, 1, 63])
    assert predict(spec) == predict(spec, options=Options(model="resource"))
    with pytest.raises(ValueError, match="resource"):
        predict(spec, options=Options(model="compat"))


def test_fixed_cold_cache_and_service_intervention():
    spec = dict(from_shape([1, 32, 8, 513, 509]), cache="cold")
    scale = {"setup": 0.9, "online_softmax": 1.2, "memory_tier": 1.1}
    old = predict(spec, options=Options(model="resource", trace=True, service_scale=scale))
    new = predict(spec, options=Options(trace=True, service_scale=scale))
    for field in ("latency_us", "accounting", "trace", "service_us"):
        assert old[field] == new[field]
    assert new["accounting"]["estimated_hbm_input_fill_bytes"] > 0


def test_prediction_reports_invalid_and_unsupported_cases():
    spec = from_shape([1, 32, 8, 1, 63])
    assert predict(dict(spec, q_heads=31))["status"] == "invalid"
    for fields in ({"family": "dsa"}, {"dtype": "fp8"}, {"layout": "paged"},
                   {"split_kv": 2}, {"boundary": "module"}):
        assert predict(dict(spec, **fields))["status"] == "unsupported"


@pytest.mark.parametrize("arrival, expected", [(0, (4, 8)), (2, (6, 8))])
def test_bandwidth_changes_with_task_arrival_and_completion(arrival, expected):
    graph = plan(
        (Resource("l2", "byte", rate_per_us=2048),),
        operation("a", "l2", 4096, unit="byte", earliest_us=arrival),
        operation("b", "l2", 12288, unit="byte"),
    )
    execution = solve(graph, trace=True)
    assert execution == solve(graph, trace=True)
    assert tuple(execution.intervals[key].end_us for key in ("a", "b")) == expected
    for op, amount in (("a", 4096), ("b", 12288)):
        assert sum((part.end_us - part.start_us) * part.rate_per_us
                   for part in execution.rate_slices if part.operation == op) == amount
    for part in execution.rate_slices:
        assert sum(chunk.rate_per_us for chunk in execution.rate_slices
                   if chunk.start_us <= part.start_us < chunk.end_us) <= 2048


def test_short_workgroup_releases_cta_for_waiting_workgroup():
    graph = plan(
        (Resource("cta", "slot", capacity=2), Resource("compute", "us", capacity=2)),
        operation("short", "compute", 1, group="a"),
        operation("long", "compute", 8, group="b"),
        operation("next", "compute", 2, group="c"),
        groups=tuple(Workgroup(key, "cta", (Claim(key, "cta"),)) for key in "abc"),
    )
    execution = solve(graph)
    assert execution.intervals["next"].start_us == 1
    assert execution.intervals["next"].waited_for == ("compute", "cta")
    assert execution.makespan_us == 8
    assert execution.peak_slots == {"cta": 2, "compute": 2}


def test_wait_graph_reports_resource_deadlock():
    graph = plan(
        (Resource("left", "slot"), Resource("right", "slot"),
         Resource("compute", "us", capacity=2)),
        operation("a0", "compute", 1, group="a"),
        operation("b0", "compute", 1, group="b"),
        operation("a1", "compute", 1, group="a", deps=("a0",),
                  acquire=(Claim("a-needs-right", "right"),), release=("a-needs-right",)),
        operation("b1", "compute", 1, group="b", deps=("b0",),
                  acquire=(Claim("b-needs-left", "left"),), release=("b-needs-left",)),
        groups=(
            Workgroup("a", "cta", (Claim("a-holds-left", "left"),)),
            Workgroup("b", "cta", (Claim("b-holds-right", "right"),)),
        ),
    )
    with pytest.raises(NoProgressError) as captured:
        solve(graph)
    assert captured.value.wait_graph["blocked_operations"] == {"a1": ["right"], "b1": ["left"]}
    assert captured.value.wait_graph["held_claims"] == {
        "a-holds-left": "left", "b-holds-right": "right",
    }


def test_validator_rejects_invalid_demands_claims_and_edges():
    resources = (Resource("slot", "slot"), Resource("math", "us"))
    a = operation("a", "math", 1)
    invalid = (
        (plan(resources, a, a), "duplicate"),
        (plan(resources, replace(a, deps=("a",))), "cyclic"),
        (plan(resources, operation("a", "absent", 1)), "service demand"),
        (plan(resources, operation("a", "math", 1, unit="byte")), "service demand"),
        (plan(resources, replace(a, acquire=(Claim("big", "slot", 2),))), "over-capacity"),
        (plan(resources, replace(a, acquire=(Claim("x", "slot"), Claim("y", "slot")))),
         "combined claims"),
        (plan(resources, replace(a, acquire=(Claim("x", "slot"),)),
              operation("b", "math", 1, release=("x",))), "precede acquire"),
        (plan(resources, replace(a, accesses=(
            AccessDemand(StateRef("K", "unprepared"), "read", 0, 1, 256),
        ))), "invalid access"),
    )
    for graph, reason in invalid:
        with pytest.raises(ValueError, match=reason):
            solve(graph)


def test_dsa_geometry_keeps_ordered_physical_rows_and_legacy_work():
    n = 129
    request = dict(id="prompt", query_tokens=n, past_tokens=0)
    shape_only = inspect_dsa_core([request])
    assert shape_only.physical_rows is None
    assert shape_only.work.unique_kv_bytes is None
    explicit = inspect_dsa_core([dict(
        request, page_table=[17, 4, 21],
        selected_ids=[list(range(row, -1, -1)) for row in range(n)],
    )])
    last = explicit.physical_rows[0][-1]
    assert list(last[:3]) == [21 * 64, 4 * 64 + 63, 4 * 64 + 62]
    assert not last.flags.writeable
    base, profile = profiles()
    legacy = fused(range(1, n + 1), n, explicit.near_slot_fraction, base, profile["rates"])
    assert explicit.work.valid_pairs == legacy["selected_pairs"]
    assert explicit.work.issued_pairs == legacy["issued_pairs"]
    assert explicit.work.issued_flops == legacy["tensor_flops"]
    assert explicit.work.kv_requested_bytes == legacy["kv_requested_bytes"]
    assert explicit.work.unique_kv_bytes == n * 576 * 2
