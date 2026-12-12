"""Post-projection C4/C128 state and compressed-cache publication."""

from dataclasses import asdict, dataclass
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.deepseek_v4 import decode as v4_decode
from attention_sim.solvers.resource import solve

PROFILE = "v4_compressor_resource.json"
VISIBLE_LIMIT = 262144


@dataclass(frozen=True)
class Route:
    ratio: int
    head_dim: int
    record_bytes: int
    state_page_tokens: int
    cache_kind: str

    @property
    def state_row_bytes(self):
        return 2 * self.head_dim * (2 if self.ratio == 4 else 1) * 4

    @property
    def stages(self):
        return ("state_update", "pool", "store") if self.ratio == 128 else ("state_update", "commit")


ROUTES = {
    "csa_main": Route(4, 512, 584, 4, "main"),
    "csa_index": Route(4, 128, 132, 4, "index"),
    "hca_main": Route(128, 512, 584, 8, "main"),
}


def shape(spec):
    variant = spec.get("variant")
    fields = dict(spec)
    kind = fields.pop("cache_kind", "main")
    name = f"{variant}_{kind}"
    if name not in ROUTES or spec.get("boundary") != "compressor":
        raise ValueError("requires the CSA main/index or HCA main prepared compressor")
    if fields.pop("cache", "hot") != "hot":
        raise ValueError("compressor profile covers hot CUDA Graph replay")
    expected_dtype = "fp8_e4m3" if kind == "index" else "fp8_ds_mla"
    if fields.pop("cache_dtype", expected_dtype) != expected_dtype:
        raise ValueError(f"requires compressor cache encoding {expected_dtype}")
    case = v4_decode.shape(dict(fields, variant="swa", boundary="core"))
    if max(case.past) >= VISIBLE_LIMIT:
        raise ValueError("compressor profile covers visible length up to 262144")
    return name, case.past


def geometry(route, past):
    r = ROUTES[route].ratio
    visible = [(p + 1) // r for p in past]
    records = [n - 1 if (p + 1) % r == 0 else None for p, n in zip(past, visible, strict=True)]
    rows = [r * (1 + (r == 4 and n > 1)) if i is not None else 0
            for i, n in zip(records, visible, strict=True)]
    return dict(batch=len(past), visible_compressed=visible, committed_records=records, state_read_rows=rows,
                committed=sum(i is not None for i in records))


def traffic(route, g):
    config = ROUTES[route]
    pooled = g["committed"] * config.head_dim * 4 if config.ratio == 128 else 0
    return dict(projection_read_bytes=g["batch"] * config.state_row_bytes,
                position_bias_read_bytes=g["batch"] * config.state_row_bytes // 2,
                state_write_bytes=g["batch"] * config.state_row_bytes,
                state_read_bytes=sum(g["state_read_rows"]) * config.head_dim * 8,
                pool_scratch_write_bytes=pooled, pool_scratch_read_bytes=pooled,
                committed_payload_bytes=g["committed"] * config.record_bytes)


def terms(route, g, hw):
    """Convert resident, useful bytes and launched work into stage demands."""
    w, config = traffic(route, g), ROUTES[route]
    batch, active = g["batch"], g["committed"]
    sms = hw["inventory"]["sm_count"]

    def l2(size, packet, ctas):
        return size / stream_rate(hw, "l2", packet, min(sms, ctas)) if size else 0.

    save_bytes = w["projection_read_bytes"] + w["position_bias_read_bytes"] + w["state_write_bytes"]
    out = dict(state_update=dict(setup_us=1., l2_us=l2(save_bytes, config.state_row_bytes, batch)))
    if config.ratio == 4:
        max_rows = max(g["state_read_rows"])
        out["commit"] = dict(setup_us=1., first_window_us=float(max_rows == 4),
                             overlapping_window_us=float(max_rows == 8),
                             l2_us=l2(w["state_read_bytes"] + w["committed_payload_bytes"],
                                      config.head_dim * 8 * max_rows, active))
    else:
        pieces = 8
        out["pool"] = dict(setup_us=1., guard_wave_us=ceil(pieces * batch / sms) - 1.,
                           active_pool_us=float(active > 0),
                           l2_useful_rate_inverse=l2(w["state_read_bytes"] + w["pool_scratch_write_bytes"],
                                                     config.ratio * config.head_dim * 8 // pieces, pieces * active))
        out["store"] = dict(setup_us=1., active_store_us=float(active > 0),
                            l2_us=l2(w["pool_scratch_read_bytes"] + w["committed_payload_bytes"],
                                     config.head_dim * 4 + config.record_bytes, active))
    return out


def load_profile(hw, path=None):
    p = read_profile(PROFILE, path)
    if (p.get("kind"), p.get("base_id")) != ("b200_v4_compressor", hw["id"]):
        raise ValueError("incompatible V4.0 compressor resource profile")
    return p


def stage_service(demand, coefficients):
    return demand.get("l2_us", 0.) + sum(demand[name] * scale for name, scale in coefficients.items())


def estimate(route, past, hw, p, *, trace=False):
    g = geometry(route, past)
    config = ROUTES[route]
    demand = terms(route, g, hw)
    phases = config.stages
    services = {stage: stage_service(demand[stage], p["routes"][route][stage])
                for stage in phases}
    # The short replay interval between ordered kernel launches is measured separately.
    gap = p["graph_gap_us"]
    services["graph_boundary"] = gap
    phases = (*phases, "graph_boundary")
    ops = tuple(PhysicalOp(s, s, s, ResourceDemand("queue", services[s], "us"),
                           (phases[i - 1],) if i else ())
                for i, s in enumerate(phases))
    result = solve(KernelPlan(route, (Resource("queue", "us"),),
                              tuple(Workgroup(s, s) for s in phases), ops))
    prediction = dict(status="estimated", family="deepseek_v4", variant=route.split("_")[0],
                      boundary="compressor", phase="decode", route=route, cache_kind=config.cache_kind,
                      latency_us=result.makespan_us, service_us=services,
                      geometry=g, traffic=traffic(route, g), compression_ratio=config.ratio,
                      state_page_tokens=config.state_page_tokens, layout=p["layout"][route],
                      cache_assumption="hot", scope="prepared_cuda_graph_compressor",
                      profile_id=p["id"], hardware_profile_id=hw["id"])
    if trace:
        prediction["trace"] = [dict(stage=n.label, **asdict(result.intervals[n.id])) for n in ops]
    return prediction


def predict(spec, hw, p, *, trace=False):
    try:
        route, past = shape(spec)
    except (KeyError, TypeError, ValueError) as exc:
        return dict(status="unsupported", reason=str(exc))
    return estimate(route, past, hw, p, trace=trace)
