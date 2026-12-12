from pytest import approx

from attention_sim import Options, predict
from attention_sim.paths.deepseek_v4.decode import PARTIAL_BYTES, TILE_FLOPS, Decode, geometry, traffic


def problem(past, variant="hca", **options):
    return dict(family="deepseek_v4", boundary="core", variant=variant,
                requests=[dict(id="r", query_tokens=1, past_tokens=past)], **options)


def test_hca_commits_and_window_rollover_are_independent():
    a, b, c = [geometry(Decode("hca", (n,)), 148) for n in (126, 127, 128)]
    assert (a.compressed, b.compressed, c.compressed) == ((0,), (1,), (1,))
    assert (b.window, c.window, b.window_pages, c.window_pages) == ((128,), (128,), 2, 3)
    work = traffic(c)
    assert work["issued_bf16_flops"] == 3 * TILE_FLOPS
    assert work["issued_fp8_flops"] == 0
    assert work["sink_terms"] == 64


def test_opt_in_predictions_preserve_split_and_pdl_topology():
    options = Options(model="resource", trace=True)
    a, b = [predict(problem(n, phase="decode"), options=options) for n in (65662, 65663)]
    assert [a["route"], b["route"]] == ["hca_direct", "hca_split"]
    assert a["launch"] == {"main": (1, 1, 1), "combine": None}
    assert b["launch"] == {"main": (1, 148, 1), "combine": (1, 1, 8)}
    assert b["geometry"]["splits"] == (11,)
    assert b["traffic"]["split_partial_bytes"] == 11 * PARTIAL_BYTES
    service = b["service_us"]
    assert service["pdl_overlap"] > 0
    assert b["latency_us"] == approx(service["main"] + service["combine"] - service["pdl_overlap"])


def test_cold_is_a_control_and_other_targets_require_own_validation():
    options = Options(model="resource")
    hot = predict(problem(4000, "swa"), options=options)
    cold = predict(problem(4000, "swa", cache="cold"), options=options)
    assert hot["status"] == cold["status"] == "estimated"
    assert cold["validation_scope"] == "isolated_cache_control"
    assert cold["latency_us"] > hot["latency_us"]
    assert predict(problem(4000, target_spec="b300"), options=options)["status"] == "scenario"
