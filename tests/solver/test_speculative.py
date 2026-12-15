import gzip
import json

import pytest
from attention_sim import Options, commit_speculative, predict
from harness.validation.speculative import RAW, prediction, score, verify, native


def run(**change):
    spec = dict(
        family="kda",
        phase="speculative",
        execution="vllm_worker",
        draft_tokens=3,
        requests=[dict(id="a", past_tokens=128)],
    )
    return predict(dict(spec, **change), options=Options(model="resource", trace=True))


@pytest.mark.parametrize("family,h", [("gdn", 32), ("kda", 96)])
@pytest.mark.parametrize("q", [2, 3, 4, 5, 8])
def test_commit_and_reject(family, h, q):
    rows = [
        dict(id=str(i), past_tokens=128, query_tokens=q, previous_accepted_tokens=i % q + 1) for i in range(3)
    ]
    pending = run(family=family, requests=rows, draft_tokens=q - 1)
    assert pending["pending"] == ["0", "1", "2"]
    assert pending["state_versions"] == dict.fromkeys(pending["pending"], 128)
    assert pending["checkpoint_capacity_bytes"] == q * 3 * h * 65536
    assert pending["traffic"]["state_read_bytes"] == 3 * h * 65536
    assert pending["traffic"]["state_write_bytes"] == pending["checkpoint_capacity_bytes"]
    counts = {"0": 1, "1": q, "2": max(1, q // 2)}
    resolved = run(
        family=family, requests=[dict(r, accepted_tokens=counts[r["id"]]) for r in rows], draft_tokens=q - 1
    )
    assert resolved["latency_us"] == pending["latency_us"]
    assert resolved["committed"]["0"]["discarded_slots"] == list(range(1, q))
    assert not resolved["state_events"][1]["rollback_slots"]
    next_rows = commit_speculative(pending, counts)
    assert next_rows == commit_speculative(resolved, {})
    next_step = run(family=family, requests=next_rows, draft_tokens=q - 1)
    for event in next_step["state_events"]:
        a = counts[event["id"]]
        assert event["read_slot"] == event["conv_offset"] == a - 1
        assert event["read_version"] == 128 + a
        assert event["writes"][-1] == dict(slot=q - 1, version=128 + a + q)
    assert pending["state_versions"]["0"] == 128


@pytest.mark.parametrize(
    "change",
    [
        dict(tp=2),
        dict(dtype="fp8"),
        dict(draft_tokens=0),
        dict(draft_tokens=8),
        dict(cache="hot"),
        dict(route="recoverssm"),
        dict(execution="prepared", boundary="module"),
        dict(requests=[dict(id="a", past_tokens=1)] * 2),
        dict(target_spec="h200"),
        dict(execution="eager"),
    ],
)
def test_unsupported(change):
    assert run(**change)["status"] == "unsupported"


@pytest.mark.parametrize(
    "args",
    [
        dict(accepted_tokens=0),
        dict(accepted_tokens=5),
        dict(previous_accepted_tokens=5),
        dict(previous_accepted_tokens=True),
        dict(query_tokens=2),
        dict(past_tokens=8190),
    ],
)
def test_invalid_request(args):
    assert run(requests=[dict(dict(id="a", past_tokens=128), **args)])["status"] == "unsupported"


def test_pending_keys_and_mixed_commit():
    y = run(requests=[dict(id="a", past_tokens=128), dict(id="b", past_tokens=128, accepted_tokens=2)])
    for d in ({}, {"a": 2, "b": 1}, {"a": 0}, {"a": 5}):
        with pytest.raises(ValueError):
            commit_speculative(y, d)
    assert [r["past_tokens"] for r in commit_speculative(y, {"a": 4})] == [132, 130]


@pytest.mark.parametrize("f", ["kda", "gdn"])
def test_resource_boundaries(f):
    y = prediction(f, 3, 12, 128, trace=True)
    assert y["geometry"]["projection_rows"] == 42
    assert y["geometry"]["graph_batch"] == 14
    assert y["core_us"] == prediction(f, 3, 12, 128, boundary="core")["latency_us"]
    assert y["latency_us"] == pytest.approx(sum(y["service_us"].values()))
    assert y["trace"][-1]["end_us"] == y["latency_us"]
    assert ("output_gate" in y["service_us"]) == (f == "kda")
    assert y["new_calibrated_parameters"] <= 8
    assert y["calibrated_parameters"] == sum(len(set(v)) for v in y["parameters"].values())
    assert native(f, 4, 1, "hot")["traffic"]["resident"]
    assert not native(f, 4, 1, "cold")["traffic"]["resident"]
    assert not native(f, 8, 64, "hot")["traffic"]["resident"]
    for sku in ("b300", "dv100p", "dv105"):
        z = prediction(f, 3, 12, 128, target=sku)
        assert z["status"] == "scenario" and not z["measured_target"] and z["latency_us"] > 0


def test_worker_guard():
    with gzip.open(RAW / "kda4.json.gz") as fd:
        sample = json.load(fd)["rows"][2]["samples"][0][0]
    y = prediction("kda", 4, 3, 128)
    sample["slots"][3][0] = 1
    with pytest.raises(ValueError, match="padding"):
        verify(sample, y, 3, 4)
    sample["slots"][3][0] = 0
    sample["events"][-1]["stream"] += 1
    with pytest.raises(ValueError, match="stream"):
        verify(sample, y, 3, 4)


def test_worker_score():
    from harness.validation.delta_reference import frozen
    from harness.validation.speculative import latency_passed

    with frozen():
        assert score()["passed"]
    report = score()
    assert latency_passed(report)
    assert report["overall"]["module"]["n"] == 240
    for control in report["controls"].values():
        assert all(set(r["accepted"]) == {1, 4} for r in control["rows"])
