from dataclasses import replace

import pytest

from attention_sim.hardware.migration.worker import target_specs
from attention_sim.problem import from_shape
from attention_sim import Options, predict
from attention_sim.memory.cache import RegionCache
from attention_sim.ir.resource import AccessDemand, KernelPlan, PhysicalOp, Resource, ResourceDemand, StateRef, Workgroup
from attention_sim.solvers.resource import solve
from attention_sim.hardware.migration.resource import check_target
from harness.validation.closure import migration
from harness.validation.worker_mla_expanded import spec


def test_private_version_requires_ordered_decision_and_committed_extent():
    ref = StateRef("kv", "page7", 1)
    write = AccessDemand(ref, "write", 0, 1, 128)
    op = PhysicalOp("stage", "stage", "g", ResourceDemand("stream", 1, "us"), accesses=(write,))
    commit = replace(op, id="publish", deps=("stage",), accesses=(), commits=(ref,))
    read = replace(op, id="consumer", deps=("publish",), accesses=(replace(write, mode="read"),))
    plan = KernelPlan("kv", (Resource("stream", "us"),), (Workgroup("g", "writer"),), (read, commit, op))
    assert solve(plan).makespan_us == 3
    assert solve(plan).committed == (ref,)
    abort = replace(commit, commits=(), rollbacks=(ref,))
    assert solve(replace(plan, ops=(op, abort))).rolled_back == (ref,)
    for invalid in [
        (op, abort, read),
        (op,),
        (op, replace(commit, deps=())),
        (op, commit, replace(read, deps=("stage",))),
        (op, commit, replace(read, accesses=(replace(write, mode="read", stop_row=2),))),
    ]:
        with pytest.raises(ValueError):
            solve(replace(plan, ops=invalid))


def test_coalesced_physical_fill_and_one_dirty_eviction():
    cache = RegionCache(64)
    assert cache.request("page", 64) == 64
    assert cache.request("page", 64) == 0 and cache.merged_reads == 1
    assert not cache.resident
    with pytest.raises(ValueError):
        cache.write("page", 64)
    cache.complete("page")
    cache.write("page", 64)
    assert cache.read("other", 64) == 64
    assert cache.writeback_bytes == 64 and cache.read("other", 64) == 0


def test_approx_retains_endpoint_and_falls_back_for_trace():
    intent = from_shape([1, 32, 1, 1, 25086])
    opts = Options(model="resource")
    ref = predict(intent, options=opts)
    approx = predict(intent, options=replace(opts, solver="approx_fast"))
    assert approx["solver"]["extrapolated_steps"] > 0
    assert approx["traffic"] == ref["traffic"]
    assert approx["latency_us"] == pytest.approx(ref["latency_us"], rel=1e-3)
    traced = predict(intent, options=replace(opts, solver="approx_fast", trace=True))
    assert traced["solver"]["extrapolated_steps"] == 0
    assert traced["latency_us"] == ref["latency_us"]


def test_expanded_fp8_storage_uses_bf16_core_and_no_writer():
    q = spec(2, 383, 2272)
    opts = Options(model="resource")
    bf = predict(q, options=opts)
    fp = predict(dict(q, kv_dtype="fp8_e4m3"), options=opts)
    assert fp["history_kv_read_bytes"] == 2 * 2272 * 576
    assert fp["boundary_us"]["core"] == bf["boundary_us"]["core"]
    assert fp["latency_us"] < bf["latency_us"]
    assert predict(dict(q, kv_dtype="fp8", boundary="kv_update"), options=opts)["status"] == "unsupported"


def test_scenario_replays_routes_and_rejects_unavailable_targets():
    assert all(set(v) == {"b200", "b300", "dv100p", "dv105"} for v in migration().values())
    spec = from_shape([1, 32, 8, 1, 2047])
    opts = Options(model="resource")
    for target in ("h200", "not_a_gpu", {}):
        assert predict(dict(spec, target_spec=target), options=opts)["status"] == "unsupported"
    for field, v in (
        ("shared_bytes_per_sm", 1024),
        ("tmem_columns", 32),
        ("max_cluster", 1),
        ("isa", "sm90"),
        ("sm", 79),
    ):
        with pytest.raises(ValueError):
            check_target(dict(target_specs()["dv105"], **{field: v}), smem=65536, columns=512, cluster=2)
