"""B200 expanded first-prompt MLA, with Q/K/V prepared by the caller."""

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.service_curve import curve
from attention_sim.microarch import mla_prefill_split, mla_nonsplit
from attention_sim.paths.mla.decode import DEFAULTS
from attention_sim.problem import integer
from attention_sim.schedules.mla_prefill import schedule


def shape_spec(b, h, q):
    return dict(
        family="mla",
        q_heads=h,
        requests=[dict(id=str(i), past_tokens=0, query_tokens=q) for i in range(b)],
    )


def shape(spec):
    if spec.keys() - DEFAULTS.keys() - {"family", "q_heads", "requests"}:
        raise ValueError("unknown expanded MLA fields")
    for k, v in DEFAULTS.items():
        if spec.get(k, v) != v:
            raise ValueError(f"MLA requires {k}={v}")
    rows = spec["requests"]
    lengths, names = set(), set()
    for row in rows:
        if set(row) != {"id", "past_tokens", "query_tokens"} or integer(
            row["past_tokens"], "past_tokens", 0
        ):
            raise ValueError("expanded MLA requires first prompts without history")
        lengths.add(integer(row["query_tokens"], "query_tokens", 2))
        if not isinstance(row["id"], str) or not row["id"] or row["id"] in names:
            raise ValueError("request IDs must be distinct non-empty strings")
        names.add(row["id"])
    if len(lengths) != 1:
        raise ValueError("expanded MLA requires uniform first prompts")
    return len(rows), integer(spec["q_heads"], "q_heads"), lengths.pop()


def predict(spec, base_path=None, runtime_path=None):
    b, h, q = shape(spec)
    if h not in (1, 2, 4, 8, 16, 32, 64, 128):
        return dict(
            status="unsupported",
            boundary="core",
            reason="outside MLA head-count coverage",
        )
    base = load(base_path)
    sched = schedule(b, h, q, base["sm"])
    splits = sched["splits"]
    name = "mla_nonsplit.json" if splits == 1 else "mla_prefill_split.json"
    p = read_profile(name, runtime_path)
    if p.get("base_id") != base["id"]:
        raise ValueError("incompatible expanded MLA profile")
    if p.get("kind") == "mla_fa4_nonsplit" and splits > 1:
        p = read_profile("mla_prefill_split.json")
    if p.get("kind") == "mla_expanded_fa4_split":
        parent = read_profile("mla_prefill.json")
        if p["prefill_id"] != parent["id"] or p["base_id"] != base["id"]:
            raise ValueError("incompatible split worker profile")
        if splits == 1:
            p = parent
    workers, stages, kn = sched["workers"], sched["q_stages"], sched["token_tile"]
    allocated = 2 * b * h * q * (192 + 192 + 256 + 128)
    payload = 2 * b * h * q * (192 + 192 + 128 + 128)
    tier = "l2" if allocated <= base["l2"] else "hbm"
    splits = sched["splits"]
    extra_geometry = {}
    if p.get("kind") == "mla_fa4_nonsplit":
        total, modeled_work = mla_nonsplit.estimate(b, h, q, base["sm"], p)
        extra_geometry["wave_work"] = modeled_work
        dominant = "persistent_forward" if q <= 256 else "varlen_forward"
        service = {dominant: total}
        launch = 0.0  # The measured forward service includes launch.
        profile_id = p["id"]
    elif p.get("kind") == "mla_expanded_fa4_split":
        w = mla_prefill_split.work(b, h, q, q, splits, base["sm"])
        service = mla_prefill_split.estimate(p, w)
        sched = dict(
            sched,
            reserved_splits=splits,
            active_splits=w["active_splits"],
            active_workers=w["active_workers"],
            max_serial_tiles=w["max_serial_tiles"],
        )
        extra_geometry = {
            key: w[key]
            for key in ("partial_write_bytes", "partial_read_bytes", "output_bytes")
        }
        total = sum(service.values())
        dominant = max(service, key=service.get)
        # The three measured stage services include their own startup costs.
        launch = 0.0
        profile_id = p["id"]
    elif p.get("kind") == "mla_expanded_fa4":
        series = p["worker_us"][f"{stages}/{kn}"]
        launch = p["launch_us"]
        limit = max(map(int, series))

        def worker_time(n, depth, reuse):
            times = {
                k: r["first"]
                + (depth - 1) * r["step"]
                + depth * reuse * r["private_step_delta"]
                for k, r in series.items()
            }
            return curve(times, n) * max(1, n / limit)

        avg_depth = sched["causal_k_tiles"] / workers
        # Distinct K/V prefixes are shared by query tiles of the same request/head.
        reuse = (
            min(1, b * h * ((q + kn - 1) // kn) / sched["causal_k_tiles"])
            if tier == "hbm"
            else 0
        )
        pipeline = max(
            worker_time(workers, avg_depth, reuse),
            worker_time(min(workers, base["sm"]), sched["max_serial_tiles"], reuse),
        )
        if stages == 1:
            pipeline = curve(
                {k: curve(t, q) - launch for k, t in p["short_us"].items()}, workers
            ) * max(1, workers / limit)
        bw = base["l2_bw"] if tier == "l2" else base["hbm"]
        io = payload / curve(bw, workers)
        splits = sched["splits"]
        combine = 0.0
        if splits > 1:
            rows = b * h * q
            combine = curve(
                {
                    k: curve(t, rows) * max(1, rows / max(map(int, t)))
                    for k, t in p["combine_us"].items()
                },
                splits,
            )
        total = launch + max(pipeline, io) + combine
        service = dict(qk_softmax_pv=pipeline, operand_io=io, split_merge=combine)
        dominant = "qk_softmax_pv" if pipeline >= io else "operand_io"
        profile_id = p["id"]
    else:
        raise ValueError("incompatible expanded MLA profile")
    pairs = b * h * q * (q + 1) // 2
    scope = (
        "Experimental split-KV timing; metadata preparation and dynamic worker costs are unresolved"
        if splits > 1 and p["kind"] == "mla_expanded_fa4"
        else "B200 BF16 uniform first-prompt prepared expanded MLA core"
    )
    return dict(
        status="estimated",
        family="mla",
        route="flash_attn_mla_prefill",
        boundary="core",
        profile_id=profile_id,
        latency_us=total,
        core_us=total,
        schedule=sched,
        launch_us=launch,
        service_us=service,
        dominant=dominant,
        validation_scope=scope,
        geometry=dict(
            **extra_geometry,
            batch=b,
            heads=h,
            query_tokens=q,
            qk_dim=192,
            value_dim=128,
            v_head_stride=256,
            v_storage_offset=128,
            valid_pairs=pairs,
            issued_tile_pairs=sched["causal_k_tiles"] * 128 * stages * kn,
            qk_flops=384 * pairs,
            pv_flops=256 * pairs,
            payload_bytes=payload,
            working_set_bytes=allocated,
            assumed_memory_tier=tier,
            partial_bytes=(b * h * q * splits * 129 * 4 if splits > 1 else 0),
        ),
    )
