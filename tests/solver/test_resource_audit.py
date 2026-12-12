from copy import deepcopy

import pytest

from harness.validation import audit_metrics as metrics
from harness.validation import audit_parameters as params
from harness.validation import audit_replay as replay
from harness.validation import audit_transfer
from harness.validation.m7 import PANELS


def test_exact_gates_do_not_infer_direction_from_latency():
    assert not metrics.latency(dict(n=5, p50=15, p90=22))["passed"]
    assert not metrics.latency(dict(n=5, p50=2, p90=30))["passed"]
    assert metrics.latency(dict(n=5, p50=10, p90=20), primitive=True)["passed"]
    assert metrics.direction(dict(correct=17, decisive=20))["passed"]
    assert metrics.direction(dict(correct=0, resolved=0))["passed"] is None
    with pytest.raises(ValueError):
        metrics.latency(dict(n=0))
    with pytest.raises(ValueError):
        replay.verify("changed", dict(p90=14), dict(p90=15))


def test_private_sensitivity_and_service_overlap():
    original = dict(id="test", services=dict(visible=4.0, overlapped=1.0, irrelevant=2.0, unused=3.0))
    before = deepcopy(original)
    private = params.Inputs()
    services = private.copy("dsa", original)["services"]

    def run():
        a, b, _ = services["visible"], services.get("overlapped"), services["irrelevant"]
        return dict(latency_us=max(a, b), service_us=dict(compute=a, load=b))

    row = params.measure(private, run, 4.0)
    assert (row["read"], row["service"], row["critical"]) == (3, 2, 1)
    assert row["latency_fields"] == ["dsa.services.visible"]
    assert services == before["services"] and original == before
    with pytest.raises(ValueError, match="baseline"):
        params.measure(private, run, 5.0)


def test_primary_route_selection():
    names = ("dense", "dsa", *replay.WORKERS, *replay.DELTA, "m7")
    scores = {name: replay.load(replay.snapshot(name)) for name in names}
    doc = metrics.summarize(scores, {}, dict(by_heads={}))
    rows = {(r["panel"], r["route"]): r for r in doc["primary"]}
    assert len(rows) == len(doc["primary"]) == 59
    assert {k[0] for k in rows} == {"dense", "dsa", *PANELS, *replay.WORKERS, *replay.DELTA}
    assert rows["dsa", "prepared_core"]["direction"]["correct"] == 31
    assert doc["interventions"]["dsa/order_grouped"]["passed"] is False
    assert doc["interventions"]["v41_module/batch"]["correct"] == 3
    assert not rows["dense", "prefill"]["passed"]
    fp8 = rows["worker_mla_fp8", "core"]
    assert fp8["passed"] and metrics.status(fp8, doc["interventions"]) == "diagnostic"
    assert not doc["diagnostics"]["rm21/worker_span"]["passed"]
    assert doc["diagnostics"]["rm21/gpu_span"]["passed"]
    assert not any("worker_span" in k[1] for k in rows)


def test_external_archive_without_proof_never_validates_target(tmp_path):
    assert not audit_transfer.archives(tmp_path / "absent")["source_available"]
    for version in ("0.24.0", "0.32.0"):
        p = tmp_path / "attention/calibration/b300_sxm/vllm" / version
        p.mkdir(parents=True)
        (p / "context.parquet").write_bytes(b"")
    result = audit_transfer.archives(tmp_path)
    assert result["matched_resource_rows"] == 0 and not result["references"]
    assert [r["exclusion"] for r in result["files"]] == [
        "version",
        "dispatch_dtype_graph_boundary_unverified",
    ]


def test_worker_ablation_holdout():
    groups = replay.supplemental()["groups"]
    assert all(d["n"] == 24 for d in groups.values())
    assert groups["unit_memory_scale"]["p50"] < groups["baseline"]["p50"]
    assert groups["shared_shell_us"]["p90"] < groups["baseline"]["p90"]
    assert groups["baseline"]["shape_direction"]["decisive"] == 31
    assert groups["unit_memory_scale"]["prior_cache_direction"]["correct"] == 19


def test_archived_evidence_preserves_digest_and_never_masks_corrupt_plain_file(tmp_path):
    import gzip
    import json

    from attention_sim.hardware.loader import digest
    from harness.validation.mla_eval import verified

    raw = {"samples": [1.25, 2.75]}
    doc = dict(raw, id=digest(raw))
    path = tmp_path / "test.json"
    packed = path.with_suffix(".json.gz")
    packed.write_bytes(gzip.compress(json.dumps(doc).encode()))
    assert verified(path) == verified(packed) == doc
    path.write_text(json.dumps(dict(doc, samples=[0])))
    with pytest.raises(ValueError, match="digest"):
        verified(path)
    path.unlink()
    packed.write_bytes(gzip.compress(json.dumps(dict(doc, samples=[])).encode()))
    with pytest.raises(ValueError, match="digest"):
        verified(path)


def test_current_parameter_audit_follows_release_scope():
    from harness.validation.resource_audit import release_parameters

    current = release_parameters({"worker_mla_fp8": {}})
    assert "worker_mla_fp8" not in current
    dense = current["dense"]["examples"]
    assert "steady.online_exposed_us" in dense["decode_long"]["latency_fields"]
    assert "steady.online_exposed_us" not in dense["decode"]["service_fields"]
    for row in current["worker_paged_fp8"]["examples"].values():
        assert "worker_paged_fp8.memory_service_scale" not in row["service_fields"]
    for row in current["expanded_fp8"]["examples"].values():
        assert row["by_category"]["reused"] > 0
        assert "local" not in row["by_category"]
    for panel in current.values():
        for row in panel["examples"].values():
            assert row["read"] >= row["service"] >= row["critical"] > 0
            assert sum(row["by_category"].values()) == row["service"]


def test_expanded_fp8_uses_the_audited_hardware_profile():
    """A direct import of the loader can silently bypass sensitivity probes."""
    from attention_sim import predict
    from attention_sim.hardware import resource
    from harness.validation.worker_mla_expanded import spec
    from unittest.mock import patch

    request = dict(spec(4, 127, 0, boundary="core"), kv_dtype="fp8_e4m3")
    with patch.object(resource, "load_resource", wraps=resource.load_resource) as load:
        assert predict(request)["status"] == "estimated"
        load.assert_called_once_with(None)
