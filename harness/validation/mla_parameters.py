"""Count unique frozen calibration leaves whose perturbation changes one prediction."""

from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

from attention_sim.hardware.loader import read_profile
from attention_sim.paths.mla import decode as mla, compact as mla_compact, fp8 as mla_fp8, module as mla_module, projected as mla_projected
from attention_sim.runtime import predict
from harness.native import persist
from harness.validation.mla_confirmation import ROOT


def fields(obj):
    for key, val in obj.items() if isinstance(obj, dict) else enumerate(obj):
        if key in ("widths", "rows", "blocks", "ratios", "sizes"):
            continue
        if isinstance(val, (dict, list)):
            for sub, k, v, path in fields(val):
                yield sub, k, v, [str(key), *path]
        elif type(val) in (int, float):
            yield obj, key, val, [str(key)]


def audit():
    spec = mla.shape_spec(32, 128, 8192)
    results = {}
    gemm_fields = dict(
        bf16=(
            "tensor",
            "memory",
            "packet_bandwidth",
            "cache",
            "tma_ready_us",
            "tmem_us",
            "launch_us",
            "epilogue_us",
            "reduction",
            "reduce_bytes_per_us",
        ),
        fp8_block=("cache", "hbm_bytes_per_us", "stages", "core"),
        nvfp4=("services",),
    )
    for dtype in ("bf16", "fp8"):
        for mode in (
            "core",
            "compact_core",
            "projected_decode",
            "compact_projected",
            "module",
        ):
            for gemm in (
                ("bf16", "fp8_block", "nvfp4") if mode == "module" else ("bf16",)
            ):
                case = dict(
                    spec,
                    kv_dtype=dtype,
                    boundary={
                        "compact_projected": "projected_decode",
                        "compact_core": "core",
                    }.get(mode, mode),
                )
                if mode.startswith("compact"):
                    case["service_model"] = "compact"
                if mode == "module":
                    case.update(projection_dtype=gemm, projection_protocol="native")
                profiles = {}

                def get(name, path=None):
                    if name not in profiles:
                        profiles[name] = read_profile(name)
                    return profiles[name]

                gp = deepcopy(mla_module._gemm_profile("b200", gemm))

                def latency():
                    mla_module.linear.cache_clear()
                    mla_module._attention.cache_clear()
                    return predict(case)["latency_us"]

                with ExitStack() as st:
                    for mod in (mla, mla_fp8, mla_projected, mla_compact):
                        st.enter_context(patch.object(mod, "read_profile", get))
                    st.enter_context(patch.object(mla_module, "_profile", get))
                    st.enter_context(
                        patch.object(mla_module, "_gemm_profile", lambda sku, d: gp)
                    )
                    baseline = latency()
                    sources = {}
                    for name, p in profiles.items():
                        keys = [
                            k
                            for k in (
                                "worker",
                                "partial_us",
                                "page_bytes_per_us",
                                "private_page_increment",
                                "launch_us",
                                "preparation_us",
                                "projection_us",
                                "partial",
                                "services",
                                "resident_saving_us",
                                "coefficients",
                            )
                            if k in p
                        ]
                        if keys:
                            sources[name] = (p, keys)
                    if mode == "module":
                        sources["gemm/" + gemm] = (gp, gemm_fields[gemm])
                    counts = {}
                    for name, (p, keys) in sources.items():
                        active = []
                        inventory = 0
                        for key in keys:
                            if isinstance(p[key], (dict, list)):
                                leaves = [
                                    (node, k, v, [key, *path])
                                    for node, k, v, path in fields(p[key])
                                ]
                            else:
                                leaves = [(p, key, p[key], [key])]
                            for node, k, v, path in leaves:
                                inventory += 1
                                # Preserve topology and interpolation cells. Perturb measured values only.
                                node[k] = v + (abs(v) * 0.0001 if v else 0.00001)
                                try:
                                    if abs(latency() - baseline) > 1e-10:
                                        active.append("/".join(path))
                                finally:
                                    node[k] = v
                        counts[name] = dict(
                            stock=inventory, active=len(active), leaves=active
                        )
                    results[f"{dtype}/{mode}/{gemm}"] = dict(
                        us=baseline,
                        total_active=sum(x["active"] for x in counts.values()),
                        by_profile=counts,
                    )
                mla_module.linear.cache_clear()
                mla_module._attention.cache_clear()
    return dict(
        shape=[32, 128, 8192],
        unit="individual numeric service ordinates or coefficients; fixed chip inventory, routing geometry and interpolation axes excluded",
        cases=results,
    )


if __name__ == "__main__":
    persist(ROOT / "reports/b200/mla/parameter_audit.json", audit())
