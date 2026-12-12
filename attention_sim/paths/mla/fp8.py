"""Static per-tensor E4M3 absorbed MLA decode on B200."""

from attention_sim.hardware.loader import load, read_profile
from attention_sim.microarch.mla_worker import estimate
from attention_sim.microarch.service_curve import curve
from attention_sim.paths.mla import decode as mla

BOUNDARIES = ("core", "q_core", "total")


def boundaries(core, dtype, batch, heads, profile):
    curves = profile["preparation_us"]

    def service(key):
        points = curves[key]
        limit = max(map(int, points))
        return curve(points, batch) * max(1, batch / limit)

    q = service(f"{dtype}/q_prepare/{heads}")
    kv = service(f"{dtype}/kv_update/0")
    return dict(
        core=core, q_prepare=q, kv_update=kv, q_core=q + core, total=kv + (q + core)
    )


def predict(spec, base_path=None, profile_path=None):
    boundary = spec.get("boundary", "core")
    if boundary not in BOUNDARIES or spec["kv_dtype"] not in ("fp8", "fp8_e4m3"):
        raise ValueError("requires E4M3 MLA decode with boundary core, q_core or total")
    b, h, k = mla.shape(dict(spec, kv_dtype="bf16", boundary="core"))
    if h not in (1, 2, 4, 8, 16, 32, 64, 128):
        return dict(
            status="unsupported",
            boundary=boundary,
            reason="outside MLA head-count coverage",
        )
    base = load(base_path)
    p = read_profile("mla_fp8_worker.json", profile_path)
    if p["kind"] != "mla_fp8_fixed_worker" or p["base_id"] != base["id"]:
        raise ValueError("incompatible B200 E4M3 MLA profile")
    out = estimate(b, h, k, base["sm"], base, p)
    times = boundaries(out["core_us"], "fp8", b, h, p)
    services = dict(out["service_us"])
    if boundary in ("q_core", "total"):
        services["q_prepare"] = times["q_prepare"]
    if boundary == "total":
        services["kv_update"] = times["kv_update"]
    return dict(
        out,
        service_us=services,
        dominant=max(services, key=services.get),
        boundary=boundary,
        latency_us=times[boundary],
        boundary_us=times,
        q_dtype="fp8_e4m3",
        kv_dtype="fp8_e4m3",
        output_dtype="bf16",
        scale_mode="static_per_tensor",
        validation_scope="B200 uniform warm paged absorbed single-token decode",
    )
