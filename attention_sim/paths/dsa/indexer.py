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
        raise ValueError("DSA profile requires equal candidate lengths within the batch")
    return len(rows), lengths.pop()


def quantities(b, n, hardware):
    from attention_sim.paths.dsa.decode_indexer import scan_geometry, selection_route

    sm = hardware["sm"]
    route, kernel = selection_route(b, n)
    g = scan_geometry(b, n, sm)
    footprint = b * (ceil(n / 64) * 64 * 132 + n * 4)
    tier = "hbm" if footprint > hardware["l2"] else "l2"
    scan = (1.0, g["splits"] / sm)
    # Native cooperative selection samples a bounded prefix, then pays a
    # second launch cost on the long route. Scores remain proportional to B*N.
    coop = kernel == "cooperative"
    limit = 16384 if coop else 32768
    extent = min(n, limit) if coop else n
    select = (1.0, float(n > 2048), max(0, extent - 2048) / 16384, float(n > limit), b * n / 1e6)
    return route, kernel, tier, scan, select


def predict(spec, base_path=None, profile_path=None):
    b, n = shape(spec)
    if b > 128 or n > 65536:
        return dict(
            status="unsupported",
            family="dsa",
            boundary="indexer",
            reason="outside B=1..128, visible length=1..65536",
        )
    hw = load(base_path)
    p = read_profile("dsa_scan.json", profile_path)
    if p["base_id"] != hw["id"]:
        raise ValueError("incompatible indexer hardware")
    topk, kernel, tier, x, y = quantities(b, n, hw)
    if kernel == "sampled":
        # Sparse length 65536 uses a separate, verified Top-K worker.
        from attention_sim.hardware.resource import load_resource
        from attention_sim.paths.dsa import decode_indexer

        resource = load_resource()
        p = decode_indexer.load_indexer_profile(resource)
        result = decode_indexer.predict(dict(spec, boundary="indexer"), resource, p)
        if result["status"] != "estimated":
            return result
        scan, select = (result["service_us"][k] for k in ("scan", "topk"))
    else:
        scan = sum(t * c for t, c in zip(x, p["rates"][tier], strict=True))
        select = sum(t * c for t, c in zip(y, p["rates"][kernel], strict=True))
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
