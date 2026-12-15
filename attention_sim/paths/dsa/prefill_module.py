"""Single-rank B200 DeepSeek-V3.2 first-prompt attention from hidden states."""

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.projections import worker_profile as gemm_profile, worker_bf16 as linear_us
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.dsa import prefill_core as dsa_prefill_core, prefill_indexer as dsa_prefill_indexer
from attention_sim.paths.dsa.module import DEFAULTS, LINEARS
from attention_sim.paths.dsa.projections import stages as projected


def predict(spec, base_path=None, profile_path=None):
    if spec.keys() - DEFAULTS.keys() - {
        "requests",
        "graph_mode",
        "logits_workspace_mib",
    } or any(spec.get(k, v) != v for k, v in DEFAULTS.items()):
        raise ValueError(
            "expected single-rank BF16 DSA prefill module with 128 heads and 64-token pages"
        )
    rows = spec["requests"]
    mode = spec.get("graph_mode", "eager")
    core = dsa_prefill_core.predict(
        dict(family="dsa", boundary="core", requests=rows), base_path
    )
    if core["status"] != "estimated":
        return dict(core, boundary="module")
    index_rows = [
        {k: v for k, v in r.items() if k not in ("selected_ids", "page_table")}
        for r in rows
    ]
    index = dsa_prefill_indexer.predict(
        dict(
            requests=index_rows,
            graph_mode=mode,
            logits_workspace_mib=spec.get("logits_workspace_mib", 512),
        ),
        base_path,
    )
    if index["status"] != "estimated":
        return dict(index, boundary="module")
    route = core["route"]
    if route != index["route"]["main"]:
        raise ValueError("inconsistent prefill dispatch")
    b, n = core["geometry"]["batch"], core["geometry"]["query_per_request"]
    tokens = b * n
    base = load(base_path)
    compact = mode == "full" and profile_path is None
    profile = read_profile("dsa_transfers.json" if compact else "dsa_prefill_module.json", profile_path)
    if profile["base_id"] != base["id"] or (not compact and profile["kind"] != "dsa_bf16_prefill_module"):
        raise ValueError("incompatible first-prompt module profile")
    sparse = route == "sparse_mqa"
    if compact:
        stages = projected(tokens, sparse=sparse, transfers=profile)
    else:
        absorbed = sparse or mode == "full"
        names = [
            "input_proj",
            "norm_rope_cache",
            "fused_q_absorbed" if absorbed else "fused_q_expanded",
        ]
        if absorbed:
            names.append("q_absorb")
        names += (
            ["sparse_q_concat", "v_up"]
            if sparse
            else ["expanded_q_concat", "expanded_k_concat", "output_copy"]
        )
        stages = {}
        grids = profile["operators"]
        for s in names:
            service = curve(grids[s], tokens)
            if tokens % 8 and s + "_unaligned" in grids:
                factors = {
                    m: us / curve(grids[s], int(m))
                    for m, us in grids[s + "_unaligned"].items()
                }
                service *= curve(factors, tokens)
            stages[s] = service
    hbm = max(base["hbm"].values())
    stages["input_proj"] = max(stages["input_proj"], 2 * 2112 * 7168 / hbm)
    projections = LINEARS if sparse else dict(LINEARS, expanded_kv_proj=(32768, 512))
    for s, (width, depth) in projections.items():
        stages[s] = max(linear_us(tokens, width, depth), 2 * width * depth / hbm)
    stages.update(indexer=index["latency_us"], core=core["latency_us"])
    total, overlap = compose(stages, core, mode, profile)
    return dict(
        status="estimated",
        family="dsa",
        phase="prefill",
        boundary="module",
        route=index["route"],
        geometry=dict(batch=b, query_per_request=n, output_shape=[tokens, 7168]),
        latency_us=total,
        service_us=stages,
        parallel_us=dict(concat_and_remap=overlap),
        selection=core["selection"],
        profile_ids=dict(
            module=profile["id"],
            core=core["profile_id"],
            indexer=index["profile_id"],
            gemm=gemm_profile()["id"],
        ),
    )


def compose(stages, core, mode, profile):
    """Combine stage times with the native concat/remap overlap."""
    overlap = 0.0
    if core["route"] == "sparse_mqa":
        group = "short" if core["geometry"]["query_per_request"] <= 1024 else "long"
        overlap = profile["overlap_fraction"][f"{mode}/{group}"] * min(
            stages["sparse_q_concat"], core["service_us"]["mapping"]
        )
    return sum(stages.values()) - overlap, overlap
