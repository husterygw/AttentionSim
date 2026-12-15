"""Build MLA layer inputs and measurement suites."""

from harness.validation.mla_confirmation import RAW, ROOT as ROOT

LOCK = RAW / "release_cases.json"


def spec(c, target, protocol="native"):
    return dict(
        family="mla",
        boundary="module",
        phase=c["phase"],
        target_spec=target,
        q_heads=c["h"],
        kv_dtype=c["cache"],
        prefill_compute_dtype=c["compute"],
        projection_dtype=c["gemm"],
        projection_protocol=protocol,
        requests=[
            dict(id=str(i), query_tokens=c["q"], past_tokens=c["p"])
            for i in range(c["b"])
        ],
    )
