import json
from pathlib import Path

import pytest

from attention_sim.hardware.loader import digest
from attention_sim.problem import from_shape
from attention_sim import Options, predict
from attention_sim.memory.cache import RegionCache
from attention_sim.hardware.resource import load_resource
from harness.resource_campaign import HOLDOUT, READY_HOLDOUT
from harness.resource_profile import _line


def test_region_capacity_and_reuse():
    cache = RegionCache(128)
    assert [cache.read(k, 64) for k in ("a", "b", "a", "c", "a", "b")] == [64, 64, 0, 64, 0, 64]
    assert cache.bytes == 128


def test_detached_fit_keeps_named_measured_units():
    assert _line([(4, 12), (8, 20), (16, 36)]) == {"setup_us": 4, "step_us": 2}


def test_frozen_resource_load_and_intrinsic_execution(tmp_path):
    doc = load_resource()
    without_id = {key: value for key, value in doc.items() if key != "id"}
    assert doc["id"] == digest(without_id)
    spec = from_shape([1, 32, 8, 1, 767])
    warm = predict(spec, options=Options(model="resource", trace=True))
    cold = predict(dict(spec, cache="cold"), options=Options(model="resource", trace=True))
    assert warm["status"] == cold["status"] == "estimated"
    assert warm["traffic"]["l2_requested_bytes"] == warm["accounting"]["kv_requested_bytes"]
    assert warm["traffic"]["hbm_fill_bytes"] == 0 < cold["traffic"]["hbm_fill_bytes"]
    assert cold["latency_us"] > warm["latency_us"]
    assert {"qk", "pv", "cp_async_issue", "l2_read", "hbm_fill", "first_k_ready"} <= {
        row["op"] for row in cold["trace"]
    }
    assert "first_k_ready" not in {row["op"] for row in warm["trace"]}
    assert all(first["start_us"] <= second["start_us"]
               for first, second in zip(cold["trace"], cold["trace"][1:]))
    altered = tmp_path / "bad.json"
    doc["memory"]["l2"]["16384"]["1"] = -1
    altered.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="digest"):
        load_resource(altered)


def test_new_holdout_has_no_historical_fixed_shapes():
    root = Path(__file__).resolve().parents[2] / "data/raw/b200"
    old = set()
    for name in ("fixed.json", "final.json", "backend.json"):
        for row in json.loads((root / name).read_text())["rows"]:
            if isinstance(row["shape"], list):
                old.add(tuple(row["shape"]))
    assert len(HOLDOUT["prefill"]) == len(HOLDOUT["decode"]) == 24
    assert not old.intersection(HOLDOUT["prefill"] + HOLDOUT["decode"])
    assert not old.intersection(READY_HOLDOUT["prefill"] + READY_HOLDOUT["decode"])
    assert not set(HOLDOUT["prefill"] + HOLDOUT["decode"]).intersection(
        READY_HOLDOUT["prefill"] + READY_HOLDOUT["decode"]
    )


@pytest.mark.parametrize("cache", ["warm", "cold"])
@pytest.mark.parametrize("shape", [[18, 32, 8, 1, 129], [12, 32, 8, 385, 0]])
def test_exact_fast_dense_reuses_only_equal_packet_cohorts(shape, cache):
    spec = dict(from_shape(shape), cache=cache)
    args = dict(model="resource", trace=True, service_scale={"memory_tier": 0.9})
    reference = predict(spec, options=Options(**args))
    fast = predict(spec, options=Options(**args, solver="exact_fast"))
    assert fast.pop("solver")["mode"] == "exact_fast"
    assert fast == reference


def test_exact_fast_reuses_resolved_warm_waves_and_rejects_other_recipes():
    spec = from_shape([128, 32, 8, 1, 767])
    options = Options(model="resource", solver="exact_fast")
    assert predict(spec, options=options)["solver"]["reused_waves"] > 0
    assert predict(dict(spec, layout="paged"), options=options)["status"] == "unsupported"
    assert predict(spec, options=Options(solver="exact_fast")) == predict(spec, options=options)
