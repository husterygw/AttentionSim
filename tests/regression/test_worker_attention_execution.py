import json

import pytest

from attention_sim.cli import main
from attention_sim.microarch.collectives import rendezvous
from attention_sim.paths.sm100 import worker_attention, worker_attention_services
from attention_sim.runtime import predict


def dense_case(**extra):
    return {
        "family": "dense",
        "boundary": "core",
        "execution": "vllm_worker",
        "q_heads": 32,
        "kv_heads": 8,
        "requests": [{"id": "r", "query_tokens": 128, "past_tokens": 0}],
        **extra,
    }


def test_worker_cli_uses_native_page_size(tmp_path, capsys):
    path = tmp_path / "problem.json"
    path.write_text(json.dumps(dense_case()))
    main(["predict", "--backend", "vllm", "--problem", str(path)])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "estimated"
    assert result["page_size"] == 16
    assert result["execution"] == "vllm_worker"


def test_failed_worker_scope_does_not_fall_back_to_isolated_profile():
    shape = [{"id": "r", "query_tokens": 1, "past_tokens": 511}]
    assert predict(dense_case(kv_heads=1, requests=shape))["status"] == "unsupported"
    assert predict(dense_case(target_spec="h200"))["status"] == "unsupported"
    assert predict(dense_case(family="dsa"))["status"] == "unsupported"


def test_dense_migration_only_claims_a_specification_floor():
    local = predict(dense_case())
    b300 = predict(dense_case(target_spec="b300"))
    dv105 = predict(dense_case(target_spec="dv105"))
    assert b300["status"] == dv105["status"] == "scenario"
    assert b300["source_latency_us"] == local["latency_us"]
    assert b300["work"] == dv105["work"]
    assert b300["latency_lower_bound_us"] < dv105["latency_lower_bound_us"]
    assert b300["transfer"]["bottleneck"] == "undetermined"
    assert "latency_us" not in b300


def test_recurrent_decode_recomputes_state_head_waves():
    requests = [{"id": str(i), "query_tokens": 1, "past_tokens": 1023} for i in range(8)]
    result = predict({
        "family": "gdn", "execution": "vllm_worker", "requests": requests,
        "target_spec": "dv105",
    })
    assert result["status"] == "scenario"
    assert result["work"]["state_head_waves"] == 4
    assert result["latency_scenario_us"][0] >= result["latency_lower_bound_us"]


@pytest.mark.parametrize(
    ("group", "ratio", "legacy"),
    [
        ("v4-swa-prefill", 0, (5.156486441711643, 0.6008421260293039,
                              0.003122532535225009, 0.013912651066376335)),
        ("v4-c4-prefill", 4, (5.723155270899659, 0.520772691439837,
                             0.032780295426724074, 0.1460547830903042)),
    ],
)
def test_v4_prefill_coalesces_proportional_terms(group, ratio, legacy):
    frozen = worker_attention_services.profile()
    assert len(frozen["services"][group]["core"]) == 3
    for b, q in ((1, 127), (3, 257), (8, 1409)):
        case = dict(kind="v4", cohort=group, ratio=ratio, b=b, q=q, p=0)
        work = worker_attention_services.demands(case, "core")
        expected = sum(
            coeff * work[key] for coeff, key in zip(
                legacy, ("launch", "row_waves", "pair_gflop", "kv_mb"), strict=True
            )
        )
        result = worker_attention_services.prediction(case, "core", frozen)
        assert result["core"] == pytest.approx(expected, abs=1e-12, rel=1e-14)


def test_v41_fused_core_charges_logical_bf16_workspace_visits():
    case = dict(kind="v41", cohort="v41-c1-prefill", ratio=1, b=2, q=192, p=0)
    work = worker_attention_services.sparse_prefill_work(case)
    window, compressed = worker_attention_services.sparse_visits(case)
    assert work["workspace_visit_mb"] == (window + compressed) * 1024 / 1e6
    assert "kv_mb" not in work


def test_v41_swa_worker_chunk_reuses_prefill_without_new_coefficients():
    spec = {
        "family": "deepseek_v41", "compress_ratio": 0, "execution": "vllm_worker",
        "requests": [{"id": "r", "query_tokens": 208, "past_tokens": 128}],
    }
    frozen = worker_attention_services.profile()
    assert frozen["service_aliases"]["v41-swa-chunk"] == "v41-swa-prefill"
    assert "v41-swa-chunk" not in frozen["services"]
    prediction = predict(spec)
    assert prediction["status"] == "estimated"
    assert prediction["route"] == "v41-swa-chunk"
    assert predict({**spec, "compress_ratio": 1})["status"] == "unsupported"
    assert predict({**spec, "target_spec": "dv105"})["status"] == "scenario"


def test_two_rank_collective_distinguishes_waiting_from_service():
    result = rendezvous([0.0, 12.0], 5.0)
    assert result["completion_us"] == 17.0
    assert result["wait_us"] == [12.0, 0.0]
    assert result["rank_interval_us"] == [17.0, 5.0]


def test_gdn_single_request_fixed_state_is_folded_into_launch():
    frozen = worker_attention.profile()
    weights = frozen["services"]["gdn-prompt-single"]
    assert set(weights) == {"startup", "tokens_k"}
    case = dict(kind="gdn", phase="chunk", b=1, q=193, p=512)
    assert worker_attention.estimate(case, frozen)["latency_us"] == pytest.approx(
        2 * weights["startup"] + weights["tokens_k"] * .193
    )


def test_native_mqa_route_is_released_by_precision():
    shape = [{"id": "r", "query_tokens": 1, "past_tokens": 512}]
    prediction = predict(dense_case(kv_heads=1, requests=shape, kv_dtype="fp8"))
    assert prediction["status"] == "estimated"
    assert prediction["route"] == "mqa-fp8"
    assert prediction["latency_us"] > 0
    assert predict(dense_case(kv_heads=1, requests=shape))["status"] == "unsupported"


def test_history_mla_worker_uses_the_prepared_history_boundary():
    spec = {
        "family": "mla",
        "execution": "vllm_worker",
        "boundary": "core",
        "requests": [{"id": "r", "query_tokens": 96, "past_tokens": 512}],
    }
    result = predict(spec)
    assert result["status"] == "estimated"
    assert result["page_size"] == 32
    assert {"current", "history", "merge"} == set(result["service_us"])
    assert predict({**spec, "page_size": 64})["status"] == "unsupported"
