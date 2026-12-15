from copy import deepcopy
import gzip
import json
import pytest
from attention_sim import Options, predict
from harness.validation.delta_module import RAW, prediction, score, verify, worker_row


@pytest.mark.parametrize("f", ["kda", "gdn"])
@pytest.mark.parametrize("phase,b,p,q", [("decode", 5, 96, 1), ("prefill", 1, 0, 5), ("chunk", 3, 512, 65)])
def test_module(f, phase, b, p, q):
    y = prediction(f, phase, b, p, q, trace=True)
    assert y["core_us"] == y["core"]["latency_us"]
    assert y["state_versions"] == {str(i): p + q for i in range(b)}
    assert y["trace"][-1]["end_us"] == y["latency_us"]
    assert y["latency_us"] == pytest.approx(sum(s["latency_us"] for s in y["steps"]))
    assert y["critical_path"] == [t["id"] for t in y["trace"]]
    assert y["new_calibrated_parameters"] <= 10
    assert y["calibrated_parameters"] == sum(len(set(v)) for v in y["parameters"].values())
    for s in y["steps"]:
        assert sum(s["service_us"].values()) == pytest.approx(s["latency_us"])
        assert len(s["projections"]) == 3
        assert list(s["service_us"])[-1] == "output"
        assert s["traffic"]["logical_state_read_bytes"] == s["state_bytes"]
        for name, g in s["projections"].items():
            assert s["service_us"][name] == max(g["weight_floor_us"], g["gemm_us"])
    first = y["steps"][0]
    if phase == "decode":
        assert first["mode"] == "FULL" and first["m"] == 8
        assert ("conv" in first["service_us"]) == (f == "gdn")
        assert ("output_gate" in first["service_us"]) == (f == "gdn")
    if phase == "prefill":
        assert first["m"] == 8 and first["tokens"] == 5 and first["mode"] == "PIECEWISE"
    if phase == "chunk":
        if f == "kda":
            assert len(y["steps"]) == 1 and first["checkpoint_offset"] == 64
            assert first["service_us"]["export"] > 0
        else:
            assert [s["tokens"] for s in y["steps"]] == [64, 1]
            assert y["steps"][1]["backend"] == "packed_decode"
            assert y["steps"][1]["m"] == 4


@pytest.mark.parametrize("sku", ["b300", "dv100p", "dv105"])
def test_scenarios(sku):
    y = prediction("gdn", "prefill", 1, 0, 1024, sku, True)
    assert y["status"] == "scenario" and not y["measured_target"] and y["assumptions"]
    assert y["latency_us"] > 0
    assert y["steps"][0]["backend"] == ("flashinfer_cp" if sku == "b300" else "flashinfer_chunked")


@pytest.mark.parametrize(
    "change",
    [
        dict(execution="prepared"),
        dict(execution="eager"),
        dict(heads=16),
        dict(target_spec="h200"),
        dict(phase="chunk"),
        dict(tp=8),
        dict(dtype="fp8"),
        dict(hidden_size=1024),
    ],
)
def test_reject_unverified(change):
    spec = dict(
        family="gdn",
        phase="prefill",
        execution="vllm_worker",
        boundary="module",
        requests=[dict(id="x", query_tokens=16)],
    )
    assert predict(dict(spec, **change), options=Options(model="resource"))["status"] == "unsupported"


def test_stream_and_dispatch_guard():
    with gzip.open(RAW / "confirm_kda_decode.json.gz") as f:
        row = json.load(f)["rows"][0]
    y = prediction("kda", "decode", 1, 96, 1, trace=True)
    sample = deepcopy(row["samples"][0])
    sample[0]["events"][-1]["stream"] += 1
    with pytest.raises(ValueError, match="stream"):
        verify(sample, y)
    sample = deepcopy(row["samples"][0])
    sample[0]["events"][0]["name"] = "unrecognized"
    with pytest.raises(ValueError, match="expected"):
        verify(sample, y)


def test_worker_timeline_controls():
    with gzip.open(RAW / "confirm_gdn_prefill.json.gz") as f:
        row = json.load(f)["rows"][0]
    measured = worker_row("gdn", "prefill", row)
    assert 0 < sum(measured["projection_busy_us"].values()) < measured["worker_busy"]
    assert 0 <= measured["worker_gap_us"] < measured["worker_span"]
    row["control"][0][0]["events"][0]["grid"][0] += 1
    with pytest.raises(ValueError, match="dispatch differ"):
        worker_row("gdn", "prefill", row)


def test_module_evidence():
    from harness.validation.delta_reference import frozen
    from harness.validation.delta_module import latency_passed

    with frozen():
        assert score()["passed"]
    report = score()
    assert latency_passed(report)
    assert report["gpu_span"]["n"] == 856
    assert all(w["worker_busy"]["passed"] for w in report["worker"].values())
