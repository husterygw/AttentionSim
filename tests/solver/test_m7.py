import json

import pytest

from harness.validation.m7 import PANELS, RAW, read, rescore, summarize
from harness.validation.m7_parameters import sensitivity
from harness.validation.m7_state import publication, sharing


def test_independent_scores_and_intervention_limits():
    scores = {name: summarize(name, rescore(name)[1]) for name in PANELS}
    assert len(scores) == 10 and all(x["passed"] for x in scores.values())
    assert sum(x["direction"]["correct"] for x in scores.values()) == 440
    assert sum(x["direction"]["decisive"] for x in scores.values()) == 459
    axes = scores["v41_module"]["interventions"]
    assert axes["batch"] == dict(correct=3, decisive=15, passed=False)
    assert axes["parity"] == dict(correct=0, decisive=1, passed=False)
    assert scores["v41_decode"]["interventions"]["locality"]["decisive"] == 0
    report = rescore("v41_module")[1]
    report["groups"]["swa"]["latency"]["p90"] = 30
    assert not summarize("v41_module", report)["passed"]


def test_publication_failure_is_isolated_and_control_is_required(tmp_path):
    doc = read(RAW / "m7/hca.json")
    assert publication(doc)["mismatched_past"] == [127, 255, 65663]
    doc["rows"][-1]["native_changed_bytes"] = [0]
    with pytest.raises(ValueError, match="direct C128"):
        publication(doc)
    bad = tmp_path / "corrupt.json"
    bad.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="digest"):
        read(bad)


def test_sharing_on_worker_and_candidate_boundary():
    result = sharing(read(RAW / "m7/sharing.json"))
    assert result["groups_checked"] == 18
    assert result["scratch_conditions"] == 5
    c1 = [e for e in result["events"] if e["ratio"] == 1]
    assert [(e["visible"], e["excluded"]) for e in c1[-3:]] == [(16383, 0), (16384, 0), (16385, 1)]
    assert all(e["main_epoch"] != e["index_epoch"] and e["changed_ids"] > 0 for e in c1)
    assert result["dummy_nonfinite_logits"] == 16385 and not result["dummy_newest"]


@pytest.mark.parametrize(
    "fault", ["index", "page", "slot", "selection", "prefix", "logits", "scratch", "candidate"]
)
def test_sharing_rejects_bad_worker_evidence(fault):
    doc = read(RAW / "m7/sharing.json")
    _, prefix, long, mixed = doc["rows"]
    step = long["steps"][-1]
    key = "language_model.model.layers.4.attn"
    if fault == "index":
        doc["layout"]["layers"][key]["index"]["allocation"] += 1
    elif fault == "page":
        step["pages"]["c1_full"]["main"][0] += 100000
    elif fault == "slot":
        step["writes"]["layers"]["2"]["index_slots"] = [1]
    elif fault == "selection":
        step["selection"][key.replace(".4.", ".5.")]["selected"] = step["selection"][
            key.replace(".4.", ".3.")
        ]["selected"]
    elif fault == "prefix":
        prefix["steps"][0]["past"] = [2048]
    elif fault == "logits":
        step["nonfinite_logits"] = 1
    elif fault == "scratch":
        mixed["scratch"]["results"]["inherited"]["equal"]["c1_full"] = False
    else:
        for name in (3, 4, 5):
            step["selection"][key.replace(".4.", f".{name}.")]["candidates"][0] = list(range(2048))
    with pytest.raises(ValueError):
        sharing(doc)


def test_sensitivity_distinguishes_hidden_work_and_restores_coefficients():
    rates = [1.0, 2.0, 0.0, 3.0]
    source = dict(v41_replay=dict(rates=rates))

    def run():
        return dict(latency_us=max(rates[:2]), service_us=dict(aux=rates[0], main=rates[1]))

    active, critical = sensitivity([("case", 0, 2.0, run)], source, [(2.0, 1.0, 2.0)])
    assert active == [{"v41_replay.rates.0", "v41_replay.rates.1"}]
    assert critical == [1]
    assert rates == [1.0, 2.0, 0.0, 3.0]
