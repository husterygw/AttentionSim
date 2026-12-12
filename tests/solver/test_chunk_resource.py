import gzip
import json
import pytest

from attention_sim import Options, predict
from harness.validation.chunk_score import RAW, score, worker_samples


def run(f, lens, p=0, worker=False, **kwargs):
    spec = dict(
        family=f,
        phase="chunk" if p else "prefill",
        execution="vllm_worker" if worker else "prepared",
        requests=[dict(id=str(i), past_tokens=p, query_tokens=q) for i, q in enumerate(lens)],
    )
    return predict({**spec, **kwargs}, options=Options(model="resource", trace=True))


@pytest.mark.parametrize("f", ["kda", "gdn"])
def test_ragged_state(f):
    lens = [63, 64, 65]
    y = run(f, lens, p=91)
    (step,) = y["steps"]
    assert y["state_versions"] == {"0": 154, "1": 155, "2": 156}
    assert step["logical_chunks"] == 4
    assert step["state_read_bytes"] == step["state_write_bytes"] == 3 * (96 if f == "kda" else 32) * 65536
    assert step["trace"][-1]["end_us"] <= y["latency_us"]
    assert y["latency_us"] == pytest.approx(sum(k["us"] for k in step["stages"]))
    assert y["calibrated_parameters"] == len(set(y["active_parameters"]))
    for chain, n in zip(step["state_transitions"], lens, strict=True):
        tiles = chain["tiles"]
        assert tiles[0]["read"] == 91 and tiles[-1]["write"] == 91 + n
        assert all(a["write"] == b["read"] for a, b in zip(tiles, tiles[1:]))
    if f == "kda":
        assert step["workspace_bytes"] == 15 * 96 * 13824
        assert step["scratch_write_bytes"] == step["scratch_read_bytes"] == 13 * 96 * 13824
        assert step["stages"][0]["grid"] == [15, 96, 1]
        assert step["tail_tokens"] == [15, 0, 1]


def test_checkpoint_and_packed_suffix():
    kda = run("kda", [65], p=256, worker=True)
    (step,) = kda["steps"]
    assert step["checkpoint_bytes"] == 96 * 65536
    assert step["state_transitions"][0]["checkpoint_version"] == 320
    assert step["state_transitions"][0]["tiles"][-2]["checkpoint"]
    assert step["auxiliary_us"]["export"] > 0
    assert not run("kda", [16], p=256, worker=True)["steps"][0]["checkpoint_bytes"]
    gdn = run("gdn", [65] * 5, p=256, worker=True)
    first, last = gdn["steps"]
    assert first["lengths"] == [64] * 5 and last["backend"] == "packed_decode"
    assert last["stages"][0]["grid"] == [4, 256, 1]
    assert last["state_transitions"][0]["from_version"] == 320
    assert gdn["state_versions"]["0"] == 321
    assert gdn["latency_us"] == pytest.approx(first["latency_us"] + last["latency_us"])
    assert "sm_issue_us" in gdn["active_parameters"]


def test_cp_tail_and_transfer():
    y = run("gdn", [32768] * 2, heads=16)
    (s,) = y["steps"]
    assert s["cp_length"] == 7680 and s["waves"] == 2
    assert s["stages"][1]["grid"] == [144, 2, 1]
    assert s["scratch_read_bytes"] > s["scratch_write_bytes"]
    assert run("kda", [128], heads=48)["steps"][0]["value_rows"] == 64
    for target in ("b200", "b300", "dv100p", "dv105"):
        result = run("gdn", [1024], target_spec=target)
        assert result["conditional_transfer"] == (target != "b200")
        assert result["steps"][0]["backend"] == (
            "flashinfer_chunked" if target.startswith("dv") else "flashinfer_cp"
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(route="native_fused"),
        dict(phase="decode", route="native_prefill"),
        dict(execution="eager"),
        dict(dtype="fp8"),
        dict(heads=12),
        dict(target_spec="h200"),
        dict(boundary="module", execution="prepared"),
        dict(requests=[dict(id="x", query_tokens=True)]),
        dict(requests=[dict(id="x", query_tokens=2)] * 2),
    ],
)
def test_unsupported(kwargs):
    assert run("kda", [17], worker=True, **kwargs)["status"] == "unsupported"


def test_worker_guards():
    for lens, p in [([17, 18], 0), ([1], 0), ([33], 15), ([1025] * 8, 0), ([64], 8192)]:
        assert run("gdn", lens, p=p, worker=True)["status"] == "unsupported"
    with gzip.open(RAW / "confirm_kda_chunk.json.gz") as stream:
        doc = json.load(stream)
    r = next(r for r in doc["rows"] if r["b"] == 2 and r["q"] > 16)
    r["samples"][0]["exports"][0]["slots"] = [1, 1]
    with pytest.raises(ValueError, match="checkpoint"):
        worker_samples(r, run("kda", [r["q"]] * 2, p=r["p"], worker=True), doc["meta"])


def test_local_evidence():
    report = score()
    for w in report["worker"].values():
        assert w["latency_passed"]
        assert all(v["latency_passed"] and v["resource"]["n"] >= 24 for v in w["by_backend"].values())
        assert w["directions"]["resource"]["passed"]
    for f in ("kda", "gdn"):
        assert report["state"][f]["n"] == 24
        assert report["native"][f]["archive"]["p90"] < 30
