from pathlib import Path

import numpy as np
import pytest

from attention_sim import Options, predict as predict_resource
from attention_sim.paths.dsa.execute import LATENT_BYTES, execute_sparse, load_sparse_profile
from attention_sim.solvers.events import EventClock, SharedBytes
from attention_sim.paths.dsa.gather_layout import locality, reorder
from attention_sim.hardware.resource import load_resource
from attention_sim.runtime import predict
from harness.validation.dsa_prefill_core import problem


def test_shared_service_reallocates_bandwidth_when_requests_arrive_or_finish():
    clock = EventClock()
    resource = SharedBytes(clock, capacity=8, per_request=8)
    finished = {}

    def submit(name):
        resource.submit(8, lambda: finished.update({name: clock.time}))

    submit("first")
    clock.after(0.5, lambda: submit("second"))
    assert clock.run() == 2
    assert finished == {"first": 1.5, "second": 2}
    assert resource.peak_active == 2


def test_dsa_default_and_runtime_use_one_resource_recipe():
    spec = problem(1, 257)
    old = predict(dict(spec, model="resource"))
    assert predict_resource(spec)["latency_us"] == pytest.approx(old["latency_us"], abs=1e-10)
    new = predict_resource(spec, options=Options(model="resource", trace=True))
    assert new["status"] == "estimated"
    assert new["latency_us"] == sum(new["service_us"].values())
    assert new["selection"] == "ordered_causal_suffix"
    assert {op["stage"] for op in new["attention_resources"]["trace"]} >= {
        "shell_q_tmem", "l2_gather4_k", "qk", "online_softmax", "l2_gather4_v", "pv", "epilogue_tmem_release",
    }
    assert new["work"]["issued_flops"] == new["attention_resources"]["tensor_flops"]
    assert predict_resource(problem(1, 1536), options=Options(model="resource"))["status"] == "unsupported"


def test_shared_latent_fill_is_issued_once_and_tile_and_cluster_capacity_are_respected():
    hw = load_resource()
    profile = load_sparse_profile(hw)
    latent = np.arange(129)
    warm = execute_sparse((latent,) * 74, hw, profile)
    cold = execute_sparse((latent,) * 74, hw, profile, warm=False, trace=True)
    extra = execute_sparse((latent,) * 75, hw, profile)
    assert warm["hbm_kv_read_bytes"] == 0
    assert cold["hbm_kv_read_bytes"] == 129 * LATENT_BYTES
    assert cold["l2_requested_bytes"] == warm["l2_requested_bytes"]
    assert extra["peak_clusters"] == warm["peak_clusters"] == 74
    assert extra["attention_us"] > warm["attention_us"]
    assert cold["issued_pairs"] == 74 * 256
    cold_ops = {(entry["row"], entry["tile"], entry["stage"]): entry for entry in cold["trace"]}
    filled = cold_ops[0, 0, "hbm_fill_tail"]["end_us"]
    assert cold_ops[1, 0, "l2_gather4_k"]["start_us"] >= filled
    assert cold_ops[0, 0, "pv"]["start_us"] >= cold_ops[0, 0, "online_softmax"]["end_us"]


def test_scattered_order_retains_work_and_does_not_accelerate_an_identical_private_layout():
    hw = load_resource()
    profile = load_sparse_profile(hw)
    ordered = np.arange(40*640).reshape(40, 640)
    shuffled = np.random.default_rng(10).permuted(ordered, axis=1)
    a, b = [execute_sparse(tuple(ids), hw, profile) for ids in (ordered, shuffled)]
    for metric in ("l2_requested_bytes", "hbm_kv_read_bytes", "tensor_flops"):
        assert a[metric] == b[metric]
    assert b["attention_us"] > a["attention_us"]


def test_gather4_grouped_permutation_preserves_instruction_lanes_and_tail():
    ordered = np.arange(2 * 127).reshape(2, 127)
    grouped = reorder(ordered, "grouped", np.random.default_rng(7))
    scattered = reorder(ordered, "shuffled", np.random.default_rng(7))
    np.testing.assert_array_equal(np.sort(grouped, axis=1), ordered)
    np.testing.assert_array_equal(np.sort(scattered, axis=1), ordered)
    np.testing.assert_array_equal(grouped[:, -3:], ordered[:, -3:])
    assert locality(ordered[0]) == (0., 0.)
    assert locality(grouped[0])[0] == 0. < locality(scattered[0])[0]
    assert locality(grouped[0])[1] > .8


def test_gather4_candidate_changes_only_layout_service_and_preserves_default_profile():
    root = Path(__file__).resolve().parents[2]
    candidate_path = root / "reports/b200/resource/dsa/gather4/candidate.json"
    hw = load_resource()
    default = load_sparse_profile(hw, root / "reports/b200/resource/dsa/stages/prior_profile.json")
    candidate = load_sparse_profile(hw, candidate_path)
    assert candidate["provenance"]["baseline_layout"] == default["id"]
    changed = {key for key, value in candidate["services"].items() if default["services"][key] != value}
    assert changed == {"hbm_scatter_extra", "layout_extra"}
    ordered = np.arange(4 * 512).reshape(4, 512)
    grouped = reorder(ordered, "grouped", np.random.default_rng(10))
    a, b = [execute_sparse(tuple(ids), hw, candidate) for ids in (ordered, grouped)]
    assert a["tensor_flops"] == b["tensor_flops"]
    assert a["hbm_kv_read_bytes"] == b["hbm_kv_read_bytes"]
    assert 0. == a["exposed_layout_service_us"] < b["exposed_layout_service_us"]


def test_k_layout_delay_participates_in_qk_dependency_without_extra_hbm_bytes():
    hardware = load_resource()
    baseline = load_sparse_profile(hardware)
    candidate = dict(baseline, layout_model="gather4_k_ready")
    ids = reorder(np.arange(74*512).reshape(74, 512), "shuffled", np.random.default_rng(19))
    result = execute_sparse(tuple(ids), hardware, candidate, trace=True)
    zero_layout = dict(candidate, services=dict(candidate["services"], hbm_scatter_extra=0.))
    control = execute_sparse(tuple(ids), hardware, zero_layout)
    assert result["hbm_kv_read_bytes"] == control["hbm_kv_read_bytes"] > 0
    assert result["tensor_flops"] == control["tensor_flops"]
    assert result["k_layout_ready_service_sum_us"] > 0
    intervals = {(e["row"], e["tile"], e["stage"]): e for e in result["trace"]}
    assert intervals[0, 0, "qk"]["start_us"] >= intervals[0, 0, "k_layout_ready"]["end_us"]


def test_same_arch_transfer_preserves_source_and_rejects_incompatible_clusters():
    from harness.validation.dsa_resource_transfer import target_services

    hw = load_resource()
    sparse = load_sparse_profile(hw)
    source = dict(sm=148, l2_bytes=hw["inventory"]["l2_bytes"], dram_bytes_s=7.7e12,
                  dense_bf16_flops_s=2.25e15, scalar_flops_s=75e12)
    result_hw, result_sparse = target_services(hw, sparse, source, source, "preserve_efficiency")
    assert result_hw == hw and result_sparse == sparse
    target = dict(source, sm=80, dram_bytes_s=0.6144e12, l2_bytes=2**26, dense_bf16_flops_s=3e14)
    projected_hw, projected_sparse = target_services(hw, sparse, source, target, "preserve_efficiency")
    assert projected_hw["inventory"]["sm_count"] == 80
    assert projected_sparse["services"]["tensor_tile_us"] > sparse["services"]["tensor_tile_us"]
    assert projected_sparse["services"]["retained_kv_bytes"] < sparse["services"]["retained_kv_bytes"]
    with pytest.raises(ValueError, match="two-CTA"):
        target_services(hw, sparse, source, dict(target, sm=81), "preserve_efficiency")
