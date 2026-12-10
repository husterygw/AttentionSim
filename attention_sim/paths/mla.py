"""B200 prepared absorbed MLA decode, using independent BF16 primitive probes."""

from math import ceil
from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.service_curve import curve
from attention_sim.problem import integer

DEFAULTS = dict(
    boundary="core",
    dtype="bf16",
    kv_dtype="bf16",
    layout="paged",
    mask="causal",
    cache="warm",
    page_size=64,
    kv_heads=1,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
)


def shape_spec(batch, heads, kv):
    return dict(
        family="mla",
        q_heads=heads,
        requests=[
            dict(id=str(i), query_tokens=1, past_tokens=kv - 1) for i in range(batch)
        ],
    )


def shape(spec):
    unknown = set(spec) - DEFAULTS.keys() - {"family", "q_heads", "requests"}
    if unknown:
        raise ValueError(f"unknown MLA fields: {sorted(unknown)}")
    for key, value in DEFAULTS.items():
        if spec.get(key, value) != value:
            raise ValueError(f"MLA core requires {key}={value}")
    h = integer(spec["q_heads"], "q_heads")
    rows = spec["requests"]
    if not rows:
        raise ValueError("empty MLA batch")
    names, lengths = set(), set()
    for row in rows:
        if (
            set(row) != {"id", "past_tokens", "query_tokens"}
            or integer(row["query_tokens"], "query_tokens") != 1
        ):
            raise ValueError("expected private-page single-token MLA decode")
        name = row["id"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("request IDs must be distinct non-empty strings")
        names.add(name)
        lengths.add(integer(row["past_tokens"], "past_tokens", 0) + 1)
    if len(lengths) != 1:
        raise ValueError("only uniform MLA decode is supported")
    return len(rows), h, lengths.pop()


def predict(spec, base_path=None, profile_path=None, launch_sm_budget=None):
    b, h, k = shape(spec)
    if h > 128 or h not in (1, 2, 4, 8, 16, 32, 64, 128):
        return dict(
            status="unsupported",
            boundary="core",
            reason="outside MLA backend head-count coverage",
        )
    base = load(base_path)
    p = read_profile("mla_worker.json", profile_path)
    if (
        p.get("kind") not in ("mla_fixed_worker", "mla_absorbed_bf16")
        or p["base_id"] != base["id"]
    ):
        raise ValueError("incompatible B200 MLA profile")
    sm = base["sm"]
    budget = (
        sm
        if launch_sm_budget is None
        else integer(launch_sm_budget, "launch_sm_budget")
    )
    if budget > sm:
        raise ValueError("launch budget exceeds physical SM count")
    if p["kind"] == "mla_fixed_worker":
        from attention_sim.microarch.mla_worker import estimate

        return estimate(b, h, k, budget, base, p)
    pages = ceil(k / 64)
    head_tile = min(64, max(16, h))
    groups = b * ceil(h / head_tile)
    # Schedule hypothesis for a kernel whose launch policy is opaque to CPU prediction.
    splits = min(32, ceil(k / 128), ceil(budget / groups))
    workers = splits * groups
    ctas = groups * pages
    leaf = p["tile_us"][str(head_tile)]
    depth = ceil(pages / splits)
    # First tile pays isolated latency. Subsequent tiles can pipeline at wave throughput.
    math_us = max(
        leaf["isolated"] + (depth - 1) * leaf["per_tile_saturated"] * sm,
        ctas * leaf["per_tile_saturated"],
    )
    cache_bytes = b * k * 576 * 2
    operand_bytes = b * h * (576 + 512) * 2
    page_table_bytes = b * pages * 4
    working_set = cache_bytes + operand_bytes + page_table_bytes
    tier = "l2" if working_set <= base["l2"] else "hbm"
    bw = base["l2_bw" if tier == "l2" else "hbm"]
    # Reuse latent across heads, both score segments and PV within a head tile.
    mem_us = working_set / min(p["page_bytes_per_us"][tier], curve(bw, workers))
    merge_us = 0.0
    partial_bytes = 0
    if splits > 1:

        def merge_cost(metric):
            return curve({n: v[metric] for n, v in p["merge_us"].items()}, splits)

        merge_us = max(merge_cost("isolated"), b * h * merge_cost("per_head_saturated"))
        partial_bytes = b * h * splits * (512 * 4 + 4)
        merge_us = max(merge_us, 2 * partial_bytes / max(bw.values()))
    service = dict(latent_page_io=mem_us, qk_online_pv=math_us, split_merge=merge_us)
    total = p["launch_us"] + max(mem_us, math_us) + merge_us
    return dict(
        status="estimated",
        family="mla",
        boundary="core",
        route="flashinfer_mla_decode",
        profile_id=p["id"],
        latency_us=total,
        core_us=total,
        service_us=service,
        launch_us=p["launch_us"],
        dominant=max(service, key=service.get),
        schedule=dict(
            status="hypothesis",
            head_tile=head_tile,
            token_tile=64,
            splits=splits,
            workers=workers,
            max_serial_tiles=depth,
        ),
        geometry=dict(
            batch=b,
            heads=h,
            kv_tokens=k,
            pages_per_request=pages,
            tail_tokens=(k - 1) % 64 + 1,
            cache_bytes=cache_bytes,
            allocated_cache_bytes=b * pages * 64 * 1152,
            q_and_output_bytes=operand_bytes,
            page_table_bytes=page_table_bytes,
            partial_bytes=partial_bytes,
            assumed_memory_tier=tier,
            qk_flops=2 * b * h * k * 576,
            pv_flops=2 * b * h * k * 512,
            score_elements=b * h * k,
            latent_output_dim=512,
        ),
    )
