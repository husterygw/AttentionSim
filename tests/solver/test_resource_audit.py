from copy import deepcopy

import pytest

from harness.validation import audit_metrics as metrics
from harness.validation import audit_parameters as params
from harness.validation import audit_transfer


def test_exact_gates_do_not_infer_direction_from_latency():
    assert not metrics.latency(dict(n=5, p50=15, p90=22))["passed"]
    assert not metrics.latency(dict(n=5, p50=2, p90=30))["passed"]
    assert metrics.latency(dict(n=5, p50=10, p90=20), primitive=True)["passed"]
    assert metrics.direction(dict(correct=17, decisive=20))["passed"]
    assert metrics.direction(dict(correct=0, resolved=0))["passed"] is None
    with pytest.raises(ValueError):
        metrics.latency(dict(n=0))


def test_private_sensitivity_and_service_overlap():
    original = dict(
        id="test",
        services=dict(visible=4.0, overlapped=1.0, irrelevant=2.0, unused=3.0),
    )
    before = deepcopy(original)
    private = params.Inputs()
    services = private.copy("dsa", original)["services"]

    def run():
        a, b, _ = (
            services["visible"],
            services.get("overlapped"),
            services["irrelevant"],
        )
        return dict(latency_us=max(a, b), service_us=dict(compute=a, load=b))

    row = params.measure(private, run, 4.0)
    assert (row["read"], row["service"], row["critical"]) == (3, 2, 1)
    assert row["latency_fields"] == ["dsa.services.visible"]
    assert services == before["services"] and original == before
    with pytest.raises(ValueError, match="baseline"):
        params.measure(private, run, 5.0)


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


def test_archived_evidence_preserves_digest_and_never_masks_corrupt_plain_file(
    tmp_path,
):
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

    current = release_parameters()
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
