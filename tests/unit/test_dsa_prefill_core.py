import numpy as np
import pytest
from attention_sim.runtime import predict
from attention_sim.paths import dsa_prefill_core, mla_prefill
from attention_sim.hardware.loader import read_profile
from attention_sim.paths.dsa_prefill_indexer import service
from harness.validation.dsa_prefill_core import problem


def test_core_reuses_expanded_dense_worker():
    dense = predict(problem(1, 1536))
    assert (
        dense["latency_us"]
        == mla_prefill.predict(mla_prefill.shape_spec(1, 128, 1536))["core_us"]
    )
    assert dense["geometry"]["output_shape"] == [1536, 128, 128]
    for b in (1, 2):
        masked = predict(problem(b, 4096))
        assert masked["route"] == "masked_mha"
        assert set(masked["service_us"]) == {"mask", "attention"}
    assert predict(problem(3, 4096))["status"] == "unsupported"


def test_causal_request_local_indices_and_pages():
    s = problem(2, 3)
    for i, r in enumerate(s["requests"]):
        r.update(page_table=[17 + i], selected_ids=[[0], [0, 1], [1, 0, 2]])
    explicit = predict(s)
    assert explicit["geometry"]["near_slot_fraction"] == 1
    assert explicit["geometry"]["output_shape"] == [6, 128, 512]
    assert explicit["geometry"]["selected_pairs"] == 12
    s["requests"][1]["page_table"] = [17]
    with pytest.raises(ValueError, match="private"):
        predict(s)
    s["requests"][1].pop("selected_ids")
    with pytest.raises(ValueError, match="complete"):
        predict(s)


@pytest.mark.parametrize(
    "bad",
    [
        [[0], [1, 1], [0, 1, 2]],
        [[1], [0, 1], [0, 1, 2]],
        [[0, -1, -1], [0, -1, 1], [1, 0, 2]],
        [[0], [0], [0, 1, 2]],
    ],
)
def test_invalid_selection(bad):
    s = problem(1, 3)
    s["requests"][0].update(page_table=[0], selected_ids=bad)
    with pytest.raises(ValueError):
        predict(s)


def test_sparse_selection_changes_latency_and_is_repeatable():
    n = 128
    p = problem(1, n)
    first = predict(p)
    assert first["selection"] == "ordered_curve" and first == predict(p)
    assert first["geometry"]["near_slot_fraction"] is None
    rng = np.random.default_rng(459)
    p["requests"][0].update(
        page_table=[8, 3], selected_ids=[rng.permutation(i + 1) for i in range(n)]
    )
    second = predict(p)
    assert second["selection"] == "explicit"
    assert 0 <= second["geometry"]["near_slot_fraction"] < 1
    assert second["latency_us"] != first["latency_us"]


@pytest.mark.parametrize("n,group", [(256, "short"), (3072, "long")])
def test_shape_only_uses_ordered_services_without_selection(monkeypatch, n, group):
    def unexpected(*args):
        pytest.fail("shape-only prediction requested an explicit selection")

    monkeypatch.setattr(dsa_prefill_core, "access", unexpected)
    profile = read_profile("dsa_prefill_core.json")
    ordered = profile["workers"][group]["ordered"]
    # Only the ordered timing curves are necessary for the default prediction.
    profile["workers"][group] = {
        "ordered": {k: v for k, v in ordered.items() if k != "locality"}
    }
    monkeypatch.setattr(dsa_prefill_core, "read_profile", lambda *args: profile)
    result = predict(problem(2, n))
    assert result["latency_us"] == service(ordered["linked"], 2, n)
    assert result["service_us"] == {
        stage: service(ordered[stage], 2, n) for stage in ("mapping", "attention")
    }


def test_resource_issued_work_and_scope():
    from attention_sim.microarch.dsa_prefill_resource import fused, profiles

    base, profile = profiles()
    tiles = [fused([k], k, 1, base, profile["rates"]) for k in (127, 128, 129)]
    assert [t["tiles"] for t in tiles] == [1, 1, 2]
    assert [t["issued_pairs"] for t in tiles] == [128, 128, 256]
    assert tiles[-1]["tensor_flops"] == 256 * 2 * 128 * (576 + 512)
    result = predict(dict(problem(1, 3072), model="resource"))
    assert result["geometry"]["selected_pairs"] == 4195328
    assert result["attention_resources"]["cluster_count"] == 74
    assert result["mapping_work"]["index_slots"] == 6291456
    assert result["selection"] == "ordered_assumption"
    assert result["latency_us"] == sum(result["service_us"].values())
    assert predict(dict(problem(1, 4096), model="resource"))["status"] == "unsupported"
    with pytest.raises(ValueError):
        predict(dict(problem(1, 127), model="invalid"))


def test_resource_trace_and_frozen_profile():
    from pathlib import Path
    from harness.calibration.dsa_prefill_resource import build

    raw = Path(__file__).resolve().parents[2] / "data/raw/b200"
    assert build(raw) == read_profile("dsa_prefill_resource.json")
    spec = dict(problem(2, 3), model="resource")
    for i, r in enumerate(spec["requests"]):
        r.update(selected_ids=[[0], [0, 1], [2, 1, 0]], page_table=[i+25])
    result = predict(spec)
    assert result["selection"] == "explicit"
    assert result["attention_resources"]["unique_kv_rows"] == 6
    assert result["geometry"]["near_slot_fraction"] == 1


def test_resource_issued_flops_against_b200_counters():
    from harness.validation.dsa_prefill_resource import RAW, REPORT, verified

    lock = verified(REPORT / "prefill_resource_frozen.json")
    cases = {
        f"fused_{r['rows']}_{r['k']}_{r['variant']}": r["prediction"]["tensor_flops"]
        for r in lock["interventions"]
    }
    counters = verified(RAW / "prefill_resource_counters.json")["rows"]
    for r in counters:
        name = r["range"]
        if name.startswith("fused_"):
            assert r["sm__ops_path_tensor_src_bf16_dst_fp32.sum"] == cases[name]
        if name.startswith("native_") and name.endswith("/attention"):
            n = int(name.split("/")[0].split("_")[-1])
            worker = predict(dict(problem(1, n), model="resource"))["attention_resources"]
            assert r["sm__ops_path_tensor_src_bf16_dst_fp32.sum"] == worker["tensor_flops"]


def test_pipeline_calibration_and_critical_path():
    from attention_sim.microarch.dsa_pipeline import fused, profiles
    from harness.calibration.dsa_pipeline import build
    from harness.validation.dsa_prefill_resource import RAW

    base, profile = profiles()
    assert build(RAW / "pipeline_primitives.json") == profile
    a, b, c = [fused([k]*74, k, base, profile) for k in (255, 256, 257)]
    assert a["tiles"] == b["tiles"] < c["tiles"]
    assert c["attention_us"] > b["attention_us"]
    assert b["attention_us"] == pytest.approx(sum(b["critical_cluster_us"].values()))
    assert fused([256]*75, 256, base, profile)["attention_us"] > b["attention_us"]
    assert c["bottleneck"] == "undetermined"
    assert predict(dict(problem(1, 127), model="resource"))["profile_id"] == read_profile("dsa_cluster_pipeline.json")["id"]
    assert predict(problem(1, 127))["selection"] == "ordered_curve"


def test_resource_dispatch_accepts_pinned_reference_and_corrects_underfill():
    from attention_sim.hardware.loader import profile_path
    from attention_sim.microarch.dsa_cluster_fill import fused, profiles

    spec = dict(problem(1, 73), model="resource")
    for filename in ("dsa_prefill_resource.json", "dsa_pipeline.json", "dsa_cluster_pipeline.json"):
        result = predict(spec, runtime_path=profile_path(filename))
        assert result["profile_id"] == read_profile(filename)["id"]
    base, p = profiles()
    partial, full = (fused([384]*n, 768, base, p) for n in (51, 74))
    assert partial["single_wave_saving_us"] > full["single_wave_saving_us"] == 0
    assert 0 < partial["attention_us"] < full["attention_us"]
    assert sum(partial["critical_cluster_us"].values()) == pytest.approx(partial["attention_us"])
