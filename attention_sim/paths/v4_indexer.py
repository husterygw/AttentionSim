"""V4-Flash CSA indexer from prepared QR, per-token input projections and state."""

from attention_sim.hardware.loader import read_profile
from attention_sim.problem import integer


def features(b, q, past):
    rows = b * q
    candidates = (q + past) // 4
    search = float(candidates > 512)
    if q == 1:
        select = [1, float(candidates > 0), search]
    else:
        select = [1, rows, search, search * rows * candidates]
    return dict(prepare=[1, rows], select=select)


def predict(spec, path=None):
    if (
        spec.get("variant") != "csa"
        or spec.get("boundary") != "indexer"
        or set(spec)
        - {
            "family",
            "variant",
            "boundary",
            "requests",
            "target_spec",
            "page_size",
            "layout",
        }
        or spec.get("layout", "paged") != "paged"
        or spec.get("page_size", 64) != 64
    ):
        raise ValueError("requires single-rank V4-Flash CSA indexer")
    req = spec["requests"]
    if (
        not req
        or any(
            set(r) - {"id", "query_tokens", "past_tokens"}
            or not isinstance(r.get("id"), str)
            or not r["id"]
            for r in req
        )
        or len({r["id"] for r in req}) != len(req)
    ):
        raise ValueError("invalid requests")
    lengths = {
        (
            integer(r.get("query_tokens", 1), "query_tokens"),
            integer(r.get("past_tokens", 0), "past_tokens", 0),
        )
        for r in req
    }
    if len(lengths) != 1:
        return dict(
            status="unsupported",
            reason="uniform lengths required by CSA indexer service",
        )
    q, past = lengths.pop()
    b = len(req)
    if b > 32 or b * q > 768 or past + q > 4096:
        return dict(status="unsupported", reason="outside TP1 V4-Flash indexer profile")
    target = spec.get("target_spec", "b200")
    hw = read_profile("dsa_portable.json")["targets"]
    if target not in hw:
        raise ValueError("unknown SM100 target")
    rates = read_profile("v4_indexer.json", path)
    if rates["kind"] != "v4_csa_indexer":
        raise ValueError("incompatible indexer profile")
    mode = "decode" if q == 1 else "prefill"
    x = features(b, q, past)
    src, dst = hw["b200"], hw[target]
    x["prepare"][1] *= src["sm"] / dst["sm"]
    if q > 1:
        x["select"][1] *= src["sm"] / dst["sm"]
        x["select"][3] *= src["dense_bf16_flops_s"] / dst["dense_bf16_flops_s"]
    stages = {
        k: sum(
            v * w
            for v, w in zip(
                feat, rates["prepare" if k == "prepare" else mode], strict=True
            )
        )
        for k, feat in x.items()
    }
    stages["shared_graph_timing_us"] = (
        -read_profile("compressor_timing.json")["graph_intercept_us"] / 8
    )
    return dict(
        status="estimated",
        family="deepseek_v4",
        variant="csa",
        boundary="indexer",
        route=mode,
        latency_us=sum(stages.values()),
        service_us=stages,
        search=(q + past) // 4 > 512,
        profile_id=rates["id"],
        scope="vLLM 0.24.0 collector CSA indexer, conditional fixed FP8-to-BF16 issue ratio on transfer",
    )
