"""Prepared FP8 paged DSA index scoring and logical Top-K on B200."""

from math import ceil
from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.service_curve import curve
from attention_sim.problem import integer

DEFAULTS = dict(
    family="dsa",
    boundary="indexer",
    layout="paged",
    page_size=64,
    index_heads=64,
    index_head_dim=128,
    top_k=2048,
    cache_dtype="fp8_e4m3",
)


def shape(spec):
    unknown = set(spec) - DEFAULTS.keys() - {"requests"}
    if unknown:
        raise ValueError(f"unknown DSA indexer fields: {sorted(unknown)}")
    for k, v in DEFAULTS.items():
        if spec.get(k, v) != v:
            raise ValueError(f"DSA indexer requires {k}={v}")
    rows = spec["requests"]
    if not rows:
        raise ValueError("empty DSA batch")
    names = set()
    lengths = set()
    for r in rows:
        if (
            set(r) != {"id", "query_tokens", "past_tokens"}
            or integer(r["query_tokens"], "query_tokens") != 1
        ):
            raise ValueError("DSA indexer requires one query token per request")
        name = r["id"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("request IDs must be distinct nonempty strings")
        names.add(name)
        lengths.add(integer(r["past_tokens"], "past_tokens", 0) + 1)
    if len(lengths) != 1:
        raise ValueError(
            "DSA profile requires equal candidate lengths within the batch"
        )
    return len(rows), lengths.pop()


def predict(spec, base_path=None, profile_path=None):
    b, n = shape(spec)
    if b > 128 or n > 65536:
        return dict(
            status="unsupported",
            family="dsa",
            boundary="indexer",
            reason="outside B=1..128, visible length=1..65536",
        )
    p = read_profile("dsa_indexer.json", profile_path)
    if p["kind"] != "dsa_fp8_indexer" or p["base_id"] != load(base_path)["id"]:
        raise ValueError("incompatible DSA profile")
    topk = "cooperative" if b <= 64 else "persistent"

    def service(table, x):
        return curve({batch: curve(pts, x) for batch, pts in table.items()}, b)

    scan = service(p["scan_page_us"], ceil(n / 64))
    size_class = "all" if n <= 2048 else "select"
    select = service(p["topk_us"][topk][size_class], n)
    return dict(
        status="estimated",
        family="dsa",
        boundary="indexer",
        latency_us=scan + select,
        service_us=dict(scan=scan, topk=select),
        route=dict(scan="deep_gemm_fp8_paged_mqa_logits", topk=topk),
        geometry=dict(
            batch=b,
            candidates_per_request=n,
            selected_per_request=min(n, 2048),
            index_key_bytes=b * n * 132,
            score_elements=b * n,
            index_dot_flops=2 * b * n * 64 * 128,
            logical_indices_shape=[b, 2048],
            invalid_index=-1,
        ),
        profile_id=p["id"],
    )
