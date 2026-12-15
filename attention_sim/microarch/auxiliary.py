"""Worker services in microseconds. Traffic includes both reads and writes."""

from attention_sim.microarch.projections import worker_profile


def vector(traffic, ops=0, *, profile=None):
    """One GPU kernel, sharing launch, minimum block time and sustained rates."""
    r = (profile or worker_profile())["parameters"]
    work = max(r["vector"], traffic / r["hbm_peak"])
    if ops:
        work = max(work, ops / r["scalar"])
    return r["launch"] + work


def head_bmm(rows, heads=128, *, profile=None):
    """Q absorb and V up are strided BF16 batches with a private matrix per head."""
    from gemm_sim import predict_projection

    hw = profile or worker_profile()
    result = {}
    for name, n, k in (("q_absorb", 512, 128), ("v_up", 128, 512)):
        y = predict_projection(dict(m=rows, n=n, k=k, groups=heads, cache="streaming", split_k=1), hw)
        # Large BMM operands and results also cross the HBM boundary.
        total = y["activation_bytes"] + y["weight_bytes"] + y["output_bytes"]
        result[name] = max(y["us"], total / hw["parameters"]["hbm_peak"])
    return result


def latent_decode(batch, heads, length, cache):
    """P64 local module, with the measured resident worker and FP32 softmax merge."""
    from math import ceil
    from attention_sim.hardware.loader import read_profile
    from attention_sim.schedules.mla import launch

    hw = worker_profile()
    r = hw["parameters"]
    fp8 = cache == "fp8"
    width = 1 if fp8 else 2
    p = read_profile("mla_fp8_worker.json" if fp8 else "mla_worker.json")
    sm = hw["sm"]
    s = launch(batch, heads, length, sm)
    qt, peers, cols = s["head_tile"], s["cta_group"], s["v_per_cta"]
    # The reference anchors were measured on the 148-SM B200.
    kernel = p["worker"][f"{qt}/{cols}/{peers}"]["service"]["32" if s["workers"] <= 32 else "148"]
    resident = kernel["first_us"] + (s["max_serial_tiles"] - 1) * kernel["next_us"]
    resident *= max(1, s["workers"] / sm)
    total = batch * (length * 576 * width + ceil(length / 64) * 4 + heads * (576 * width + 1024))
    tier = "l2" if total <= hw["l2_bytes"] else "hbm"
    io = total / r[tier + "_peak"]
    # Only the unhidden part of a private cache miss extends the resident kernel.
    if tier == "hbm":
        resident += io * p["private_page_increment"]["hbm"]["148"]
    core = p["launch_us"] + max(resident, io)
    splits = s["splits"]
    if splits > 1:
        padded = batch * ceil(heads / qt) * qt
        partials = padded * splits * (1024 + 8 * (512 // (cols * peers)))
        # One publish and one read per partial, one final output.
        core += vector(2 * partials + padded * 1024, profile=hw)
        if s["merge"] == "separate":
            core += p["launch_us"]
    return dict(
        core=core,
        kv_update=vector(batch * 576 * (2 + width), profile=hw),
        q_prepare=vector(batch * heads * 576 * (2 + width), profile=hw),
        **head_bmm(batch, heads, profile=hw),
    )
