from copy import deepcopy
import json

import pytest

from attention_sim import Options, predict
from attention_sim.paths.delta.recurrent import STATE
from harness.validation.recurrent import ROOT, audit, read, score
from harness.validation.recurrent_panel import spec


def run(problem):
    return predict(problem, options=Options(model="resource", trace=True))


@pytest.mark.parametrize("family,heads,grid,tiles", [("gdn", 32, [4, 256, 1], 4), ("kda", 96, [8, 96, 1], 1)])
def test_resident_state_and_padded_graph(family, heads, grid, tiles):
    request = spec(family, heads, 5, "worker")
    request["requests"][0]["past_tokens"] = 256
    result = run(request)
    assert result["geometry"]["grid"] == grid
    assert result["geometry"]["launched_ctas"] == 8 * heads * tiles
    assert result["geometry"]["active_ctas"] == (8 if family == "kda" else 5) * heads * tiles
    assert (
        result["traffic"]["logical_read_bytes"]
        == result["traffic"]["logical_write_bytes"]
        == 5 * heads * STATE
    )
    assert result["state_versions"]["0"] == 257 and result["state_versions"]["4"] == 97
    assert len(result["state_transitions"]) == 5
    assert result["trace"][-1]["stage"] == "publish"
    assert result["trace"][-1]["end_us"] == result["latency_us"]
    stages = result["service_us"].copy()
    setup = stages.pop("fill")
    assert result["latency_us"] == pytest.approx(setup + max(stages.values()))
    assert ("conv_silu" in result["fused_order"]) == (family == "kda")
    assert result["calibrated_parameters"] == len(set(result["active_parameters"]))
    assert result["status"] == "estimated"


def test_displacement_and_writeback():
    hot, cold, ring = [run(spec("gdn", 32, 8, mode)) for mode in ("hot", "cold", "rotating")]
    assert hot["traffic"]["estimated_hbm_bytes"] == 0
    assert 0 < cold["traffic"]["estimated_hbm_bytes"] < ring["traffic"]["estimated_hbm_bytes"]
    assert cold["traffic"]["deferred_write_bytes"] == 8 * 32 * STATE
    assert run(spec("gdn", 64, 1024, "hot"))["geometry"]["grid"] == [4, 64, 1024]
    assert run(spec("kda", 96, 16, "hot"))["traffic"]["residency"] == "streaming"


@pytest.mark.parametrize(
    "change",
    [
        dict(route="triton"),
        dict(dtype="fp8"),
        dict(state_dtype="bf16"),
        dict(boundary="module", execution="prepared"),
        dict(heads=12),
        dict(phase="prefill"),
        dict(execution="eager"),
        dict(cache="hot"),
        dict(requests=[dict(id="0", query_tokens=2)]),
        dict(requests=[dict(id="0", past_tokens=0)]),
        dict(requests=[dict(id="a", past_tokens=1)] * 2),
        dict(target_spec="h200"),
        dict(draft_tokens=3),
    ],
)
def test_unsupported(change):
    problem = spec("kda", 96, 1, "worker")
    assert run({**problem, **change})["status"] == "unsupported"


@pytest.mark.parametrize("sku", ["b300", "dv100p", "dv105"])
def test_transfer_is_conditional(sku):
    query = spec("kda", 96, 32, "worker")
    result = run(dict(query, target_spec=sku))
    assert result["status"] == "scenario" and not result["measured_target"]
    assert result["source_latency_us"] == run(query)["latency_us"]
    assert result["assumptions"]
    if sku.startswith("dv"):
        assert result["geometry"]["waves"] > run(query)["geometry"]["waves"]
        assert result["latency_us"] > result["source_latency_us"]


def test_reject_unrelated_holdout():
    doc = read("kda_worker_confirm")
    for field, value in [("slots", [0]), ("kernel", "not_the_worker"), ("samples_us", [1])]:
        corrupted = deepcopy(doc)
        corrupted["rows"][0][field] = value
        with pytest.raises(ValueError):
            audit(corrupted, True, True)


def test_frozen_holdout():
    report = score()
    assert report == json.loads((ROOT / "reports/b200/resource/recurrent/score.json").read_text())
    assert report["worker_passed"]
    for family in ("gdn", "kda"):
        worker = report["panels"][family + "_worker_confirm"]
        assert worker["groups"]["worker"]["resource"]["count"] == 42
        assert worker["direction"]["passed"]
        assert report["panels"][family + "_native"]["archive_shapes"] == 44
        assert report["panels"][family + "_native_confirm"]["passed"]
