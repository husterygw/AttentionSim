"""Post-projection V4.1 Full-layer cache publication on B200."""

from dataclasses import asdict, dataclass
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.paths.deepseek_v41 import decode as v41_decode
from attention_sim.solvers.resource import solve

PROFILE = "v41_compressor_resource.json"
STAGES = ("save", "main_store", "wk", "index_store")
STATE_ROWS, STATE_ROW_BYTES = 8, 4096


@dataclass(frozen=True)
class Compressor:
    ratio: int
    past: tuple[int, ...]
    graph_batch: int


def shape(spec, graph_batches):
    if (spec.get("boundary"), spec.get("phase", "decode"), spec.get("target_spec", "b200"),
            spec.get("device", "b200"), spec.get("mode", "full"), spec.get("index_cache_dtype", "fp8_e4m3")) != (
            "compressor", "decode", "b200", "b200", "full", "fp8_e4m3"):
        raise ValueError("requires the default B200 V4.1 Full-layer prepared compressor")
    if any(key in row for row in spec["requests"] for key in ("selected_indices", "swa_pages", "compressed_pages")):
        raise ValueError("compressor input describes logical requests before index selection")
    d = v41_decode.shape(dict(spec, boundary="core"), graph_batches)
    if not d.ratio or d.cache != "hot":
        raise ValueError("requires hot C1 or C2 Full-layer preparation")
    return Compressor(d.ratio, d.past, d.graph_batch)


def geometry(case):
    r, m = case.ratio, case.graph_batch
    b = len(case.past)
    visible = tuple((p+1)//r for p in case.past)
    published = tuple(n-1 if (p+1)%r == 0 else None for p, n in zip(case.past, visible, strict=True))
    commits = sum(i is not None for i in published)
    return dict(batch=b, graph_batch=m, publish_count=commits, published_records=published,
                visible_compressed=visible, state_rows_written=b if r == 2 else 0,
                state_rows_read=commits if r == 2 else 0, launch_ctas={
                    "save": m+ceil(m/2) if r == 2 else m,
                    "main_store": m, "index_store": m,
                }, wk_issued_flops=2*m*512*128, wk_useful_flops=2*commits*512*128)


def traffic(case, work):
    b, m, n = work["batch"], work["graph_batch"], work["publish_count"]
    return dict(projected_reads=b*2048*case.ratio, state_reads=work["state_rows_read"]*STATE_ROW_BYTES,
                state_writes=work["state_rows_written"]*STATE_ROW_BYTES, latent_writes=n*1024,
                wk_activation_reads=m*1024, wk_weight_reads=512*128*2, wk_output_writes=m*256,
                main_payload_writes=n*288, index_payload_writes=n*132)


def route(case, work):
    if case.ratio == 1:
        return "c1"
    return "c2_publish" if work["publish_count"] else "c2_state"


def wk_route(batch):
    return "cutlass" if 2 <= batch <= 16 else "nvjet"


def features(case, work, hw):
    n, m = work["publish_count"], work["graph_batch"]
    w = traffic(case, work)
    save_io = w["projected_reads"]+w["state_reads"]+w["state_writes"]+w["latent_writes"]
    save_l2 = save_io / stream_rate(hw, "l2", 4096, work["batch"])
    return dict(save=(1., float(case.ratio == 2), float(case.ratio == 2 and n > 0), save_l2),
                main_store=(1., float(n > 0), n/32.),
                wk=(float(wk_route(m) == "nvjet"), float(wk_route(m) == "cutlass")),
                index_store=(1., float(n > 0), n/32.))


def estimate(case, hw, p, *, trace=False):
    g = geometry(case)
    demands = features(case, g, hw)
    us = {s: sum(a*b for a, b in zip(demands[s], p["stages"][s], strict=True)) for s in STAGES}
    gap = p["graph_gap_us"]
    ops = (
        PhysicalOp("save", "save_pool_rmsnorm", "save", ResourceDemand("queue", us["save"], "us")),
        PhysicalOp("main", "rope_nvfp4_store", "main", ResourceDemand("aux", us["main_store"], "us"), ("save",)),
        PhysicalOp("wk", "bf16_index_k_projection", "wk", ResourceDemand("queue", us["wk"], "us"), ("save",)),
        PhysicalOp("index", "norm_rope_fp8_index_store", "index", ResourceDemand("queue", us["index_store"], "us"), ("wk",)),
        PhysicalOp("publish", "publish_ready", "publish", ResourceDemand("queue", gap, "us"), ("main", "index")),
    )
    plan = KernelPlan("v41_compressor", (Resource("queue", "us"), Resource("aux", "us")),
                      tuple(Workgroup(o.id, o.label) for o in ops), ops)
    result = solve(plan)
    answer = dict(status="estimated", family="deepseek_v41", boundary="compressor", phase="decode",
                  route=route(case, g), latency_us=result.makespan_us,
                  service_us=dict(us, graph_boundary=gap), geometry=g, traffic=traffic(case, g),
                  layout=p["layouts"][str(case.ratio)], wk_kernel_family=wk_route(g["graph_batch"]),
                  profile_id=p["id"], hardware_profile_id=hw["id"],
                  scope="prepared_hot_cuda_graph_publication")
    if trace:
        answer["trace"] = [dict(stage=o.label, **asdict(result.intervals[o.id])) for o in ops]
    return answer


def predict(spec, hw, *, trace=False):
    try:
        p = read_profile(PROFILE)
        if (p["kind"], p["base_id"]) != ("b200_v41_compressor", hw["id"]):
            raise ValueError("incompatible V4.1 compressor profile")
        case = shape(spec, p["graph_batches"])
        if route(case, geometry(case)) not in p["verified_routes"]:
            raise ValueError("the native compressor route has no passing independent validation")
    except (KeyError, IndexError, TypeError, ValueError, FileNotFoundError) as exc:
        return dict(status="unsupported", reason=str(exc))
    return estimate(case, hw, p, trace=trace)
