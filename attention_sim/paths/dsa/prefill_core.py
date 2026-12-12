"""Prepared BF16 DSA first-prompt core on a single B200."""

from attention_sim.hardware.loader import load, read_profile
from attention_sim.paths.mla import prefill as mla_prefill
from attention_sim.paths.dsa.prefill_indexer import main_route, service
from attention_sim.paths.dsa.prefill_selection import access


def estimate(b, n, near, base_path=None, profile_path=None):
    route = main_route(n)
    if route == "dense_mha":
        worker = mla_prefill.predict(mla_prefill.shape_spec(b, 128, n), base_path)
        times = {"attention": worker["latency_us"]}
        linked = times["attention"]
        profile_id = worker["profile_id"]
    else:
        p = read_profile("dsa_prefill_core.json", profile_path)
        if (
            p["kind"] != "dsa_bf16_prefill_core"
            or p["base_id"] != load(base_path)["id"]
        ):
            raise ValueError("incompatible DSA prefill core profile")
        profile_id = p["id"]
        grid = p["workers"][
            "masked" if route == "masked_mha" else ("short" if n <= 1024 else "long")
        ]
        if near is None or route == "masked_mha":
            pattern = "striped" if route == "masked_mha" else "ordered"
            times = {
                stage: service(points, b, n)
                for stage, points in grid[pattern].items()
                if stage != "locality"
            }
        else:

            def services(pattern):
                return {s: service(g, b, n) for s, g in grid[pattern].items()}

            lo, hi = services("random"), services("ordered")
            low, high = lo.pop("locality"), hi.pop("locality")
            span = high - low
            weight = max(0, min(1, (near - low) / span)) if span > 1e-8 else 1.0
            times = {s: lo[s] + weight * (hi[s] - lo[s]) for s in lo}
        linked = times.pop("linked")
    k = min(n, 2048)
    return dict(
        status="estimated",
        family="dsa",
        boundary="core",
        phase="prefill",
        route=route,
        profile_id=profile_id,
        latency_us=linked,
        core_us=linked,
        service_us=times,
        composition_us=linked - sum(times.values()),
        geometry=dict(
            batch=b,
            query_per_request=n,
            selected_pairs=b * (k * (k + 1) // 2 + (n - k) * k),
            visible_pairs=b * n * (n + 1) // 2,
            output_shape=[b * n, 128, 512 if route == "sparse_mqa" else 128],
            near_slot_fraction=near,
        ),
    )


def predict(spec, base_path=None, profile_path=None):
    model = spec.get("model", "curve")
    if model not in ("curve", "resource", "portable"):
        raise ValueError("expected curve, resource or portable model")
    defaults = dict(
        family="dsa",
        boundary="core",
        layout="paged",
        page_size=64,
        top_k=2048,
        cache_dtype="bf16",
        q_heads=128,
    )
    allowed = {"requests", "model"}
    if model == "portable":
        allowed.add("target_spec")
    if set(spec) - defaults.keys() - allowed or any(
        spec.get(k, v) != v for k, v in defaults.items()
    ):
        raise ValueError("expected paged single-rank BF16 DSA core with 128 main heads")
    reqs = spec["requests"]
    keys = {"id", "query_tokens", "past_tokens"}
    trace_keys = {"selected_ids", "page_table"}
    traced = any(trace_keys & r.keys() for r in reqs)
    if any(set(r) != (keys | trace_keys if traced else keys) for r in reqs):
        raise ValueError(
            "expected complete request-local selections and physical page tables"
        )
    b, _, n = mla_prefill.shape(
        dict(q_heads=128, requests=[{k: r[k] for k in keys} for r in reqs])
    )
    if b > 128 or b * n > 8192:
        return dict(
            status="unsupported",
            boundary="core",
            reason="requires B<=128 and total query tokens<=8192",
        )
    route = main_route(n)
    near = access(b, n, reqs) if traced else None
    if model in ("resource", "portable"):
        if route != "sparse_mqa":
            return dict(status="unsupported", route=route, reason=f"{model} model requires sparse_mqa")
        from attention_sim.microarch import dsa_cluster_fill
        distinct = b * n
        if traced:
            # Requests own disjoint physical pages. Count the union of valid local IDs.
            import numpy as np
            distinct = 0
            for request in reqs:
                seen = np.zeros(n, dtype=bool)
                for row in request["selected_ids"]:
                    a = np.asarray(row)
                    seen[a[a >= 0]] = True
                distinct += int(seen.sum())
        if model == "portable":
            from attention_sim.microarch import dsa_portable
            return dsa_portable.estimate(b, n, near, distinct, spec.get("target_spec", "b200"), base_path, profile_path)
        estimator = dsa_cluster_fill.estimate
        if profile_path is not None:
            candidate = read_profile("sparse resource profile", profile_path)
            if candidate["kind"] == "dsa_sm100_head128_resource":
                from attention_sim.microarch import dsa_prefill_resource
                estimator = dsa_prefill_resource.estimate
            elif candidate["kind"] == "dsa_head128_pipeline" and "single_wave_fill_us" not in candidate:
                from attention_sim.microarch import dsa_pipeline
                estimator = dsa_pipeline.estimate
        return estimator(b, n, near, distinct, base_path, profile_path)
    pred = estimate(
        b, n, near if route == "sparse_mqa" else None, base_path, profile_path
    )
    pred["selection"] = (
        ("explicit" if traced else "ordered_curve")
        if route == "sparse_mqa"
        else ("dense_causal" if route == "dense_mha" else "causal_topk_mask")
    )
    return pred
