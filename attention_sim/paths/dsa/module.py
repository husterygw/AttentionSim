"""Single-rank V3.2 BF16 decode with a frozen shape-only or supplied Top-K trace."""

from math import ceil


from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.dsa.projections import stages as projected
from attention_sim.paths.dsa import indexer as dsa_indexer, sparse_core as dsa_sparse_core
from attention_sim.microarch.projections import worker_profile as gemm_profile, worker_bf16 as linear_us
from attention_sim.problem import integer

DEFAULTS = dict(
    family="dsa",
    boundary="module",
    layout="paged",
    page_size=64,
    q_heads=128,
    cache_dtype="bf16",
    index_heads=64,
    index_head_dim=128,
    top_k=2048,
)
SEED = 34137
# BF16 library GEMMs specified as (output channels, input channels).
LINEARS = dict(
    index_kw_proj=(192, 7168),
    q_proj=(24576, 1536),
    index_q_proj=(8192, 1536),
    output_proj=(7168, 16384),
)


def predict(spec, base_path=None, profile_path=None):
    if set(spec) - DEFAULTS.keys() - {"requests", "selection_seed"} or any(
        spec.get(k, v) != v for k, v in DEFAULTS.items()
    ):
        raise ValueError("module requires single-rank 128-head BF16 V3.2 paged decode")
    rows = spec["requests"]
    fields = {"page_table", "selected_ids"}
    trace = any(fields & set(r) for r in rows)
    if trace and (not all(fields <= set(r) for r in rows) or "selection_seed" in spec):
        raise ValueError(
            "supply a complete selection and page table per request or a synthetic seed"
        )
    index_spec = dict(
        family="dsa",
        boundary="indexer",
        requests=[{k: v for k, v in r.items() if k not in fields} for r in rows],
    )
    b, n = dsa_indexer.shape(index_spec)
    if b > 128 or n > 65536 or (b > 32 and not 2048 <= n <= 32768):
        return dict(
            status="unsupported",
            family="dsa",
            boundary="module",
            reason="outside the joint B200 indexer and sparse-core profiles",
        )
    k = min(n, 2048)
    if profile_path is not None:
        raise ValueError("DSA module uses the shared projection profile")
    if trace:
        # Explicit layouts must retain the measured dependence on locality.
        core_rows = rows
        core = dsa_sparse_core.predict(
            dict(family="dsa", boundary="sparse_core", q_heads=128, requests=core_rows), base_path
        )
    else:
        core = uniform_core(b,n,k,synthetic(rows,spec,b,n,k))
    if core["status"] != "estimated" or core["geometry"]["selected_per_request"] != k:
        raise ValueError("module requires exactly min(visible length, 2048) valid selections")
    index = dsa_indexer.predict(index_spec, base_path)
    base = load(base_path)
    p = gemm_profile()
    stages = projected(b,decode=True)
    # The full layer streams more weights than B200 L2; isolated hot weight probes
    # still have to service the corresponding layer weight traffic in steady state.
    bw = max(base["hbm"].values())
    for name, nbytes in dict(
        input_proj=2 * 2112 * 7168,
        q_absorb=2 * 128 * 128 * 512,
        v_up=2 * 128 * 512 * 128,
    ).items():
        stages[name] = max(stages[name], nbytes / bw)
    for name, (width, depth) in LINEARS.items():
        stages[name] = max(linear_us(b, width, depth), 2 * width * depth / bw)
    stages.update(
        scan=index["service_us"]["scan"],
        topk=index["service_us"]["topk"],
        sparse_core=core["latency_us"],
    )
    # After Top-K, the side stream remaps IDs while the main stream packs Q.
    # The attention worker waits until both operands are ready.
    overlap = min(stages["concat_q"], core["service_us"]["index_mapping"])
    return dict(
        status="estimated",
        family="dsa",
        boundary="module",
        route="vllm_nvidia_deepseek_v32",
        core_backend=core["backend"],
        topk_backend=index["route"]["topk"],
        latency_us=sum(stages.values()) - overlap,
        parallel_us=dict(concat_q_and_index_mapping=overlap),
        service_us=stages,
        selection="supplied" if trace else "synthetic_uniform",
        geometry={**core["geometry"], "output_shape": [b, 7168]},
        profile_ids=dict(
            module=p["id"],
            indexer=index["profile_id"],
            core=core["profile_id"],
            gemm=gemm_profile()["id"],
        ),
    )


def synthetic(rows, spec, b,n,k):
    import numpy as np
    rng = np.random.default_rng(
        integer(spec.get("selection_seed", SEED), "selection_seed", 0)
    )
    pages = ceil(n / 64)
    table = rng.permutation(b * pages).reshape(b, pages)
    core_rows = [
        dict(
            r,
            page_table=t.tolist(),
            selected_ids=rng.choice(n, k, replace=False).tolist(),
        )
        for r, t in zip(rows, table)
    ]
    return core_rows


def uniform_core(b,n,k,rows):
    from attention_sim.microarch.projections import worker_profile
    _,_,_,_,feature = dsa_sparse_core.geometry(dict(requests=rows,q_heads=128))
    p = read_profile("dsa_uniform.json")
    r = p["decode"]
    hw = worker_profile()
    # A cluster occupies two SMs. A wave streams selected latent rows,
    # sharing the same 576-element loads across all 128 query heads.
    capacity = hw["sm"]//2
    cost = 0
    for start in range(0,b,capacity):
        active = min(b-start,capacity)
        traffic = active * k * 576 * 2
        rate = hw["parameters"]["hbm_peak"]
        cost += r["first"] + max((ceil(k/64)-1)*r["step"], traffic/rate)
    return dict(status="estimated",backend="FLASHMLA_SPARSE",profile_id=p["id"],
        geometry=dict(batch=b,heads=128,selected_per_request=k,visible_per_request=n,
                      unique_pages=round(b*2**feature[0]),selected_payload_bytes=b*k*576*2,
                      adjacent_slot_fraction=feature[1]),
        latency_us=r["mapping"]+cost,service_us=dict(index_mapping=r["mapping"],fused_attention=cost))
