"""Prepared BF16 DSA first-prompt core on a single B200."""

from attention_sim.hardware.loader import load, read_profile
from attention_sim.paths.mla import prefill as mla_prefill
from attention_sim.paths.dsa.prefill_indexer import main_route, service
from attention_sim.paths.dsa.prefill_selection import access


def wave_work(b, n, sm):
    """One cluster per causal row. Full tiles after the first run in steady state."""
    from math import ceil

    pairs = sm // 2
    cap = min(2048, n)
    full, tail = divmod(cap, 128)
    extra = 128 * full * (full - 1) // 2 + full * tail + (n - cap) * 15
    return (ceil(b * n / pairs), b * extra / pairs)


def sparse_stages(b, n, near, distinct, profile, src, dst):
    # Fixed launch and per-wave fill, followed by the issued KV tiles.
    waves, steady = wave_work(b, n, dst["sm"])
    launch, first, step = profile["attention"]
    setup, per_row = profile["mapping"]
    scalar = src["scalar_flops_s"] / dst["scalar_flops_s"]
    per_sm = dst["sm"] / src["sm"]
    tensor = src["dense_bf16_flops_s"] / dst["dense_bf16_flops_s"]
    order = 1.0
    if near is not None:
        # Independently calibrated gather exposure for explicit page traces.
        order += (read_profile("dsa_portable.json")["parameters"]["shuffle_factor"] - 1) * (1 - near)
    compute = first * waves * scalar * per_sm + step * steady * tensor * per_sm * order
    # A warm replay must at least stream the nonresident Q, output, IDs and unique KV.
    payload = b * n * (128 * (576 + 512) * 2 + 2048 * 4) + distinct * 576 * 2
    io = max(0, payload - dst["l2_bytes"]) / (dst["dram_bytes_s"] / 1e6)
    return dict(mapping=setup + per_row * (b * n - 1) * scalar, attention=launch + max(compute, io))


def estimate(b, n, near, base_path=None, profile_path=None):
    route = main_route(n)
    if route == "dense_mha":
        worker = mla_prefill.predict(mla_prefill.shape_spec(b, 128, n), base_path)
        times = {"attention": worker["latency_us"]}
        linked = times["attention"]
        profile_id = worker["profile_id"]
    else:
        p = read_profile("dsa_masked.json", profile_path)
        if p["kind"] != "dsa_bf16_prefill_core" or p["base_id"] != load(base_path)["id"]:
            raise ValueError("incompatible DSA prefill core profile")
        profile_id = p["id"]
        grid = p["workers"]["masked"]["striped"]
        times = {stage:service(points,b,n) for stage,points in grid.items()}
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
    if set(spec) - defaults.keys() - allowed or any(spec.get(k, v) != v for k, v in defaults.items()):
        raise ValueError("expected paged single-rank BF16 DSA core with 128 main heads")
    reqs = spec["requests"]
    keys = {"id", "query_tokens", "past_tokens"}
    trace_keys = {"selected_ids", "page_table"}
    traced = any(trace_keys & r.keys() for r in reqs)
    if any(set(r) != (keys | trace_keys if traced else keys) for r in reqs):
        raise ValueError("expected complete request-local selections and physical page tables")
    b, _, n = mla_prefill.shape(dict(q_heads=128, requests=[{k: r[k] for k in keys} for r in reqs]))
    if b > 128 or b * n > 8192:
        return dict(
            status="unsupported",
            boundary="core",
            reason="requires B<=128 and total query tokens<=8192",
        )
    route = main_route(n)
    near = access(b, n, reqs) if traced else None
    compact = route == "sparse_mqa" and model == "curve"
    if compact or model in ("resource", "portable"):
        if route != "sparse_mqa":
            return dict(status="unsupported", route=route, reason=f"{model} model requires sparse_mqa")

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
        if compact:
            from attention_sim.hardware.migration.worker import target_specs

            hw = target_specs()["b200"]
            p = read_profile("dsa_prefill_stages.json", profile_path)
            if p["base_id"] != load(base_path)["id"]:
                raise ValueError("incompatible sparse prefill calibration")
            times = sparse_stages(b, n, near, distinct, p, hw, hw)
            total = sum(times.values())
            return dict(
                status="estimated",
                family="dsa",
                boundary="core",
                phase="prefill",
                route=route,
                profile_id=p["id"],
                latency_us=total,
                core_us=total,
                service_us=times,
                composition_us=0.0,
                selection="explicit" if traced else "ordered_assumption",
                geometry=dict(
                    batch=b,
                    query_per_request=n,
                    selected_pairs=b * (min(n, 2048) * (min(n, 2048) + 1) // 2 + max(n - 2048, 0) * 2048),
                    distinct_rows=distinct,
                    visible_pairs=b * n * (n + 1) // 2,
                    output_shape=[b * n, 128, 512],
                    near_slot_fraction=near,
                ),
            )
        if model == "portable":
            from attention_sim.microarch import dsa_portable

            return dsa_portable.estimate(
                b, n, near, distinct, spec.get("target_spec", "b200"), base_path, profile_path
            )
        from attention_sim.paths.dsa import execute
        from attention_sim.hardware.resource import load_resource
        hw=load_resource()
        from attention_sim import Options
        return execute.predict_sparse({k:v for k,v in spec.items() if k!="model"},hw, Options(),profile_path=profile_path)
    pred=estimate(b,n,None,base_path,profile_path)
    pred["selection"]="dense_causal" if route=="dense_mha" else "causal_topk_mask"
    return pred
