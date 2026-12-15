import json
from copy import deepcopy

import pytest

from attention_sim import Options, predict
from attention_sim.hardware.migration import resource as transfer
from attention_sim.hardware.resource import load_resource
from attention_sim.paths.deepseek_v41 import resources as model
from harness.calibration import v41_resources as calibration
from harness.calibration.v41_worker_module import spec
from harness.validation import v41_resources as audit

OPTS = Options(model="resource", trace=True)


def test_primitive_only_rebuild(monkeypatch):
    read = calibration.verified

    def guarded(path):
        assert path.stem in ("hardware", "probes", "probe", "worker", "stages")
        return read(path)

    monkeypatch.setattr(calibration, "verified", guarded)
    p = calibration.build()
    assert p == model.load(load_resource())
    assert sum(len(group) for group in p["parameters"].values()) == 19
    assert 0 < p["parameters"]["core"]["exposure"] <= 1
    assert set(p["parameters"]["projection"]) == {"split_k"}


def test_default_only_uses_frozen_resources(monkeypatch):
    hw = load_resource()
    p = model.load(hw)
    lock = audit.read(audit.DATA / "lock.json")
    assert p["id"] == lock["profile_id"]

    def fail(*a, **k):
        pytest.fail("training or reference estimator reached during inference")

    monkeypatch.setattr(calibration, "build", fail)
    monkeypatch.setattr(model.decode, "estimate", fail)
    monkeypatch.setattr(model.indexer, "estimate", fail)
    monkeypatch.setattr(model.compressor, "estimate", fail)
    for row in (lock["rows"][0], lock["rows"][1], lock["rows"][-1]):
        for role, forecast in row["forecasts"].items():
            value = predict(spec(role, row["past"]), options=OPTS)
            assert value["latency_us"] == forecast and value["profile_id"] == p["id"]
            assert value["diagnostic_scope"].startswith("experimental")
            assert max(s["end_us"] for s in value["trace"]) == forecast
            for key in ("prepare_context", "output_context", "input_context"):
                assert value["service_us"][key] == 0


def test_projection_grid_matches_local_graph_dispatch():
    from math import prod

    rows = audit.read(audit.RAW / "v41_padding/stages.json")["rows"]
    for row in rows:
        for role, x in row["native"].items():
            m = x["graph_batch"]
            if not role.endswith("full"):
                continue
            index, compressor = (
                prod(x["leaves"][k]["events"][0]["launch"]["grid"])
                for k in ("index_weight", "compressor_projection")
            )
            assert (index, compressor) == model.split_grid(m, int(role[1]))


def test_resource_caps_perturbations_and_trace():
    hw = load_resource()
    p = model.load(hw)
    original = deepcopy(p)
    parsed = model.layer.parse(spec("c1_full", [516] * 2), p["graph_batches"])
    work = model.geometry(parsed, p, hw["inventory"])
    elapsed, active, critical = audit.sensitivity(parsed, work, p, hw["inventory"])
    assert p == original and set(critical) <= set(active)
    assert 0 < len(critical) <= len(active) <= 19
    assert {"index.publish", "projection.split_k", "graph.launch", "core.tile"} <= set(active)
    rates = p["parameters"]["rates"]
    assert model.bw(rates, "hbm", 148) == rates["hbm_peak"]
    rates["mxfp8"] /= 2
    assert model.estimate(parsed, work, p, hw["inventory"])["latency_us"] > elapsed
    assert model.load(hw) == original


def test_new_cohort_is_disjoint_and_limits_are_strict():
    p = model.load(load_resource())
    lock = audit.read(audit.DATA / "lock.json")
    assert audit.digest(audit.freeze(p)) == lock["id"]
    report = json.loads(audit.OUTPUT.read_text())
    assert report["gates"]["passed"] and report["profile_id"] == p["id"]
    for name, count in (("regression", 3080), ("fresh", 730)):
        part = report[name]
        assert part["errors"]["overall"]["resources"]["n"] == count
        assert part["counts"]["largest"]["count"] <= 19
        assert all(v["resources"]["p50"] < 15 and v["resources"]["p90"] < 30 for v in part["errors"].values())
    fresh = report["fresh"]
    assert fresh["directions"]["batch"]["resources"]["decisive"] > 0
    assert audit.gates(p, {"fresh": fresh})["passed"]
    p["parameters"]["extra"] = dict.fromkeys("abcd", 1)
    assert not audit.gates(p, {"fresh": fresh})["passed"]
    fresh["errors"]["swa"]["resources"]["p50"] = 15
    assert not audit.gates(model.load(load_resource()), {"fresh": fresh})["passed"]


@pytest.mark.parametrize("role", audit.ROLES)
def test_same_schedule_recomputes_stages_and_preserves_source(role):
    req = spec(role, [1918] * 15)
    b = predict(req, options=OPTS)
    for target in ("b300", "dv100p", "dv105"):
        trial = predict(dict(req, target_spec=target), options=OPTS)
        assert trial["status"] == "scenario" and trial["validation_scope"] == "conditional_same_schedule"
        assert trial["source_latency_us"] == b["latency_us"]
        assert set(trial["policies_us"]) == set(transfer.POLICIES)
        assert trial["geometry"]["tiles"] == b["geometry"]["tiles"]
        if target.startswith("dv"):
            assert trial["latency_us"] > b["latency_us"]
            assert trial["service_us"]["core"] != b["service_us"]["core"]
    assert predict(req, options=OPTS) == b


def test_incompatible_target_is_rejected(monkeypatch):
    targets = transfer.target_specs()
    targets["dv105"]["shared_bytes_per_sm"] = 65536
    monkeypatch.setattr(transfer, "target_specs", lambda: targets)
    req = dict(spec("c2_full", [516]), target_spec="dv105")
    assert predict(req, options=OPTS)["status"] == "unsupported"
