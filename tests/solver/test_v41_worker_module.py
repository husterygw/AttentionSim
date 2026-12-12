import pytest

from attention_sim import Options, predict
from attention_sim.paths.deepseek_v41.worker_module import parse, schedule
from harness.calibration.v41_worker_module import spec


def test_v41_module_lowers_full_branches_without_double_counting_outputs():
    service = dict(input_qkv=6., compressor_projection=4., input_index_weight=3.,
                   norm=1., query=6., swa=2., save=4., main_store=3., wk=2., index_store=2.,
                   index_q=3., indexer=10., core=18., output_grouped=7., output_b=9.)
    _, parallel = schedule(service, "full", {})
    _, serial = schedule(service, "full", {}, serial=True)
    p = parallel.intervals
    assert p["save"].start_us == p["query"].start_us
    assert p["main_store"].start_us == p["wk"].start_us
    assert p["indexer"].start_us >= p["index_q"].end_us
    assert p["output_grouped"].start_us == p["core"].end_us
    assert parallel.makespan_us < serial.makespan_us


def test_v41_module_prepared_index_work_uses_captured_rows_and_no_filler_tokens():
    case, role, index = parse(spec("c1_reindex", (63, 99, 129)), (1, 2, 4))
    assert role == "reindex" and case.graph_batch == 4
    assert index.lengths == (64, 100, 130, 0)
    assert index.candidates[-1] == ()
    with pytest.raises(ValueError):
        parse(dict(spec("c1_full", (8192,))), (1, 2, 4))


def test_published_v41_module_role_budget_uses_existing_boundaries():
    opts = Options(model="resource", trace=True)
    p = predict(spec("c2_reuse", (129, 130, 131)), options=opts)
    assert p["status"] == "estimated" and p["graph_batch"] == 4
    assert not {"indexer", "compressor_projection", "index_q", "wk"} & set(p["service_us"])
    assert {"input_qkv", "swa", "core", "output_b"} <= set(p["service_us"])
    assert predict(dict(spec("swa", (127,)), target_spec="b300"), options=opts)["status"] == "unsupported"
