import pytest

from attention_sim import Options, predict


def module(variant, past, **fields):
    spec = dict(family="deepseek_v4", variant=variant, boundary="module", execution="vllm_worker",
                requests=[dict(id=str(i), past_tokens=p) for i, p in enumerate(past)])
    return predict(dict(spec, **fields), options=Options(model="resource", trace=True))


def test_swa_module_groups_and_cost_partition():
    result = module("swa", [129])
    assert result["status"] == "estimated"
    assert result["graph_batch"] == 1
    assert result["grouped_gemm"] == dict(groups=8, m=1, n=1024, k=4096, logical_flops=67108864)
    assert result["new_compressed_records"] == 0
    assert "indexer" not in result["stages_us"]
    assert result["latency_us"] == pytest.approx(sum(result["service_us"].values()))


def test_csa_module_uses_live_commits_with_a_padded_capture_graph():
    result = module("csa", [2, 3, 7])
    assert result["status"] == "estimated"
    assert result["batch"] == 3
    assert result["graph_batch"] == 4
    assert result["new_compressed_records"] == 2
    assert result["history_records"] == (0, 1, 2, 0)
    spans = {x["stage"]: x for x in result["trace"]}
    assert spans["indexer"]["start_us"] >= spans["main_compressor"]["end_us"]
    assert spans["indexer"]["start_us"] >= spans["index_compressor"]["end_us"]
    assert result["latency_us"] == pytest.approx(sum(result["service_us"].values()))


def test_worker_hca_publication_scope_and_invalid_target():
    assert module("hca", [127])["status"] == "unsupported"
    assert module("csa", [127], target_spec="b300")["status"] == "unsupported"
    assert module("csa", [8191])["status"] == "unsupported"
