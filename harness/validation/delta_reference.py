"""TP1 projections. GemmSim owns tiling, split-K, weight misses and reduction."""

from functools import lru_cache
from math import ceil

from attention_sim.hardware.loader import digest
from attention_sim.hardware.migration.worker import target_specs



@lru_cache(maxsize=4)
def hardware(target):
    from gemm_sim.hardware import load_profile
    from gemm_sim.hardware.migration.transfer_rules import migrate_library

    if target in ("b200", "b300"):
        return load_profile("library", target, precision="bf16")
    src = load_profile("library", "b200", precision="bf16")
    specs = target_specs()
    dst = specs[target]
    model = migrate_library(
        src,
        device=target,
        sm=dst["sm"],
        l2_bytes=dst["l2_bytes"],
        tensor_ratio=dst["dense_bf16_flops_s"] / specs["b200"]["dense_bf16_flops_s"],
        hbm_ratio=dst["dram_bytes_s"] / specs["b200"]["dram_bytes_s"],
    )
    return dict(model, id=digest(model))


def coefficients(m, n, k, plan, p):
    """Distinct interpolated calibration cells of the selected BF16 plan."""
    tn, tm, bk, cx, cy, group, split = plan
    blocks = ceil(m / (tm * cy)) * ceil(n / (tn * cx)) * cx * cy * split
    names = {"launch_us", "epilogue_us", "tmem_us"}

    def points(grid, value):
        grid = sorted(map(float, grid))
        return {
            max((v for v in grid if v <= value), default=grid[0]),
            min((v for v in grid if v >= value), default=grid[-1]),
        }

    width = min(tn, tm) if min(tn, tm) < 64 else max(tn, tm)
    for w in points(p["tensor"][str(group)]["widths"], width):
        names.update(f"tensor.{group}.{key}.{w:g}" for key in ("flops_per_us", "overlap"))
    for num in points(p["memory"]["hbm"]["blocks"], blocks):
        names.add(f"hbm.{num:g}")
    for count in (1, 6):
        size = (2 * m * k + count * 2 * n * k + 4 * m * n) / p["l2_bytes"]
        for ratio in points(p["cache"]["ratios"], size):
            names.add(f"cache.{ratio!r}")
    names.update(("tma_ready_us.l2", "tma_ready_us.hbm"))
    packets = p["packet_bandwidth"]
    rates = packets["bytes_per_us_per_cta"]
    for packet in points(rates, 2 * bk * max(tn, tm)):
        names.add(
            "packet.saturation"
            if rates[str(int(packet))] * blocks >= packets["saturation_bytes_per_us"]
            else f"packet.{packet:g}"
        )
    if split > 1:
        for s in points(p["reduction"], split):
            grid = p["reduction"][str(int(s))]
            for size in points(grid, m * n):
                names.add(f"reduction.{s:g}.{size:g}")
            if m * n > max(map(int, grid)):
                names.add("reduce_bytes_per_us")
    return frozenset(names)


@lru_cache(maxsize=4096)
def projection(target, m, n, k, hbm=None):
    from gemm_sim.paths.sm100.search import predict
    from gemm_sim.registry import library_prediction

    p = hardware(target)
    if target in ("b200", "b300"):
        result = library_prediction(dict(m=m, n=n, k=k, dtype="bf16"), p)["prediction"]
    else:
        result = predict((m, n, k), p)
    names = coefficients(m, n, k, result["schedule"], p)
    return result, names


def state_services(f, profile, used, ratio, hbm, gemm, cells):
    def primitive(key, units=None):
        value = profile[f][key]
        if units is None:
            used.add(f + "." + key)
            return value * ratio if key == "single_read" else value
        used.update((f + "." + key + ".fill", f + "." + key + ".step"))
        return value[0] + units * value[1] * ratio

    return primitive


def vector_services(shared, primitive, hbm, ratio):
    from attention_sim.hardware.loader import read_profile

    def auxiliary(key, units):
        shared.update((key + ".fill", key + ".step"))
        if key == "gdn_packed_conv":
            pair = read_profile("gdn_packed.json")["stages"]["conv"]
        else:
            pair = read_profile("chunk_resource.json")["aux"][key]
        return pair[0] + pair[1] * units * ratio

    return auxiliary


from contextlib import contextmanager, ExitStack
from unittest.mock import patch


def output_gate(m,h,shared,hbm,memory):
    from attention_sim.hardware.loader import read_profile
    fill, step = read_profile("chunk_resource.json")["aux"]["kda_gate"]
    shared.update(("kda_gate.fill", "kda_gate.step"))
    return fill + m * h * step * memory


@contextmanager
def frozen():
    """Only for the original signed forecasts, never for current accuracy."""
    from attention_sim.paths.delta import module, speculative
    from harness.validation import delta_module

    with ExitStack() as stack:
        for model in (module, speculative):
            stack.enter_context(patch.object(model, "hardware", hardware))
            stack.enter_context(patch.object(model, "projection", projection))
        from harness.validation import audit_parameters
        import sys

        stack.enter_context(patch.object(audit_parameters, "delta_projection", sys.modules[__name__]))
        stack.enter_context(patch.object(module, "convolution", lambda f,side,*args: side["conv"]))
        stack.enter_context(patch.object(speculative, "output_gate", output_gate))
        stack.enter_context(patch.object(module, "vector_services", vector_services))
        stack.enter_context(patch.object(module, "state_services", state_services))
        stack.enter_context(patch.object(delta_module, "projection", projection))
        yield
