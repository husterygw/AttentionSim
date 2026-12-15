"""Resource plan for BF16 expanded MLA prefill and paged history on B200."""

from dataclasses import asdict, dataclass
from math import ceil

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import stream_rate
from attention_sim.ir.resource import KernelPlan, PhysicalOp, Resource, ResourceDemand, Workgroup
from attention_sim.microarch.service_curve import curve
from attention_sim.schedules.mla_chunk import history_chunks, rectangle
from attention_sim.schedules.mla_prefill import schedule as causal_schedule
from attention_sim.solvers.resource import solve

PROFILE = "worker_mla_expanded.json"
BATCHES = (1, 2, 4, 8)
HEADS = 128
PAGE = 32
LATENT_BYTES = (512 + 64) * 2
VALUE = 128
QK = 192
WORKSPACE = 65536
MODEL_LENGTH = 16384


@dataclass(frozen=True)
class Prefill:
    batch: int
    query: int
    past: int
    workspace: int
    boundary: str

    @property
    def phase(self):
        return "chunk" if self.past else "prefill"


def parse(spec):
    defaults = dict(family="mla", execution="vllm_worker", dtype="bf16", kv_dtype="bf16", q_heads=HEADS,
                    prefill_compute_dtype="bf16", projection_dtype="bf16", page_size=PAGE, layout="paged",
                    target_spec="b200", capture_max_length=MODEL_LENGTH)
    if (set(spec) - defaults.keys() - {"requests", "boundary", "phase", "workspace_tokens"}
        or any(spec.get(k, v) != v for k, v in defaults.items())):
        raise ValueError("expected native B200 BF16 expanded MLA with private P32 pages")
    boundary = spec.get("boundary", "core")
    workspace = spec.get("workspace_tokens", WORKSPACE)
    if (boundary not in ("core", "forward_mha", "kv_update") or type(workspace) is not int
        or not PAGE <= workspace <= WORKSPACE or workspace % PAGE):
        raise ValueError("unsupported expanded MLA boundary or workspace geometry")
    rows = spec["requests"]
    private = any("pages" in r for r in rows)
    fields = {"id", "query_tokens", "past_tokens"} | ({"pages"} if private else set())
    if len(rows) not in BATCHES or any(set(r) != fields or type(r["query_tokens"]) is not int
       or type(r["past_tokens"]) is not int for r in rows):
        raise ValueError("expected a uniform batch of 1, 2, 4 or 8 prefill requests")
    names = [r["id"] for r in rows]
    lengths = {(r["query_tokens"], r["past_tokens"]) for r in rows}
    if len(lengths) != 1 or any(not isinstance(x, str) or not x for x in names) or len(set(names)) != len(names):
        raise ValueError("request IDs must be unique and all requests must have the same Q and P")
    q, p = lengths.pop()
    case = Prefill(len(rows), q, p, workspace, boundary)
    phase = spec.get("phase", case.phase)
    if (p < 0 or q < 2 or case.batch * q > 8192 or q + p > MODEL_LENGTH
        or phase not in (("chunk",) if p else ("prefill", "context"))):
        raise ValueError("MLA query and history shape is outside the native scope")
    if private:
        count = ceil((p + q) / PAGE)
        if any(len(r["pages"]) != count or any(type(i) is not int or i < 0 for i in r["pages"]) for r in rows):
            raise ValueError("expected a complete P32 page table")
        if len({i for r in rows for i in r["pages"]}) != count * case.batch:
            raise ValueError("the expanded MLA profile covers private pages")
    return case


def load_worker_profile(hardware, path=None):
    prof = read_profile(PROFILE, path)
    if (prof["kind"], prof["base_id"]) != ("b200_worker_mla_expanded_bf16", hardware["id"]):
        raise ValueError("incompatible B200 expanded MLA profile")
    return prof


def release_profile(hw):
    p = load_worker_profile(hw)
    service = read_profile("mla_projection.json")
    if p["id"] != service["source"]:
        raise ValueError("mismatched MLA projection services")
    p["gemm_grid"] = service["services"]
    p["services"] = {k:v for k,v in p["services"].items() if not k.startswith(("current_", "history_"))}
    p["services"].update(service["attention"], projection=[])
    p["id"] = service["id"]
    return p


def attention_work(q, lengths, hardware, *, causal):
    b, sm = len(lengths), hardware["inventory"]["sm_count"]
    if causal:
        launch = causal_schedule(b, HEADS, q, sm)
        m = launch["q_tile"] * launch["q_stages"]
        n = launch["token_tile"]
        tiles = launch["causal_k_tiles"]
        grid = launch["grid"]
        splits = launch["splits"]
        pairs = b * HEADS * q * (q + 1) // 2
    else:
        launch = rectangle(HEADS, q, lengths, sm)
        m, n = launch["q_tile"], launch["k_tile"]
        tiles, splits = launch["issued_tiles"], launch["reserved_splits"]
        grid = [launch["grid_x"], 1, 1]
        pairs = sum(lengths) * HEADS * q
    q_tiles = b * HEADS * ceil(q / m)
    q_rows = b * HEADS * q
    flops = 2 * (QK + VALUE)
    unique = (q_rows * (QK + VALUE) + HEADS * sum(lengths) * (QK + VALUE)) * 2
    footprint = unique + HEADS * sum(lengths) * VALUE * 2  # V is a view of the 256-wide projection.
    requests = q_rows * (QK + VALUE) * 2 + tiles * n * (QK + VALUE) * 2
    active = min(sm, grid[0])
    return dict(grid=grid, q_tile=m, kv_tile=n, split_count=splits, q_tiles=q_tiles,
                q_rows=q_rows, logical_pairs=pairs, issued_tile_pairs=tiles * m * n,
                logical_flops=pairs * flops, issued_flops=tiles * m * n * flops,
                qkv_unique_bytes=unique, kv_l2_requested_bytes=requests, working_set_bytes=footprint,
                l2_rate=stream_rate(hardware, "l2", 16384, active),
                hbm_rate=stream_rate(hardware, "hbm", 16384, active),
                hbm_bytes=unique if footprint > hardware["inventory"]["l2_bytes"] else 0)


def gemm_reference(tokens, grid):
    if "first_us" in grid:
        # One 128-row wave is covered by the isolated fill measurement.
        flops = 2 * max(0, tokens - 128) * 512 * HEADS * 256
        return grid["first_us"] + flops / grid["bf16"]
    return curve(grid, tokens) * max(1., tokens / max(map(int, grid)))


def record(kind, segment, index, key, features, **evidence):
    return dict(kind=kind, segment=segment, index=index, key=key, features=features, **evidence)


def recipe(case, hardware, gemm_grid):
    b, q, p = case.batch, case.query, case.past
    chunks = history_chunks(b, p, case.workspace, PAGE) if p else []
    stages = []

    def consume(segment, index, lengths, causal):
        tokens = sum(lengths)
        if not causal:
            bytes_ = tokens * LATENT_BYTES * 2
            stages.append(record("gather", segment, index, "gather", (1., min(bytes_, 36e6) / 1e6,
                                max(0., bytes_ - 36e6) / 1e6), bytes=bytes_))
        projected = tokens * HEADS * 256 * 2
        stages.append(record("projection", segment, index, "projection", (1., gemm_reference(tokens, gemm_grid),
                            projected / 1e6), bytes=projected, gemm_m=tokens))
        concat = tokens * (HEADS * (128 + QK) + 64) * 2
        stages.append(record("concat", segment, index, "concat", (1., concat / 1e6), bytes=concat))
        g = attention_work(q, lengths, hardware, causal=causal)
        if g["split_count"] != 1:
            raise ValueError("FA4 split route has no native expanded worker profile in this scope")
        key = f"{segment}_{g['q_tile']}"
        stages.append(record("attention", segment, index, key, (1., g["q_tiles"] / 128.,
                             g["issued_flops"] / 1e9, g["q_rows"] / 1e4), geometry=g))

    def transfer(kind, segment, index, tokens, count=1, lse=False):
        row_bytes = VALUE * 2 + 4 * lse
        bytes_ = tokens * HEADS * row_bytes * (3 if kind == "merge" else 2)
        stages.append(record(kind, segment, index, kind, (count, bytes_ / 1e6), bytes=bytes_))

    consume("current", -1, [q] * b, True)
    if not p:
        transfer("copy", "current", -1, b * q)
    for i, chunk in enumerate(chunks):
        consume("history", i, chunk["lengths"], False)
        if len(chunks) > 1:
            continuation = int(chunk["starts"][0] > 0)
            if continuation:
                transfer("merge", "history", i, q, lse=True)
            writes = len(chunk["lengths"]) - continuation
            if writes:
                transfer("copy", "history", i, writes * q, count=2, lse=True)
    if p:
        transfer("merge", "history", len(chunks) - 1, b * q, lse=True)
    return stages, chunks


def _dot(coefficients, features):
    return sum(a * b for a, b in zip(coefficients, features, strict=True))


def execute(stages, profile, *, trace=False):
    resources = [Resource("fixed", "us"), Resource("tc_online", "us")]
    group = Workgroup("prefill", "expanded_mla")
    ops, previous, intervals = [], (), []
    for i, stage in enumerate(stages):
        ident = str(i)
        label = f"{stage['segment']}_{stage['kind']}"
        key = stage["key"]
        if stage["kind"] == "attention":
            shared = "fa4_" + str(stage["geometry"]["q_tile"])
            if shared in profile["services"]:
                key = shared
        coeff = profile["services"][key]
        features = stage["features"]
        if stage["kind"] == "attention":
            g = stage["geometry"]
            ops.append(PhysicalOp(ident, label + "_launch", group.id,
                                  ResourceDemand("fixed", _dot(coeff[:2], features[:2]), "us"), previous))
            branches = (("tc_online", "us", _dot(coeff[2:], features[2:]), None),
                        ("l2", "byte", g["kv_l2_requested_bytes"], g["l2_rate"]),
                        ("hbm", "byte", g["hbm_bytes"], g["hbm_rate"]))
            for name, unit, amount, rate in branches:
                resource = name
                if rate is not None:
                    resource = f"{ident}_{name}"
                    resources.append(Resource(resource, unit, rate_per_us=rate))
                ops.append(PhysicalOp(f"{ident}_{name}", label + "_" + name, group.id,
                                      ResourceDemand(resource, amount, unit), (ident,)))
            previous = tuple(f"{ident}_{name}" for name, *_ in branches)
        else:
            ops.append(PhysicalOp(ident, label, group.id, ResourceDemand("fixed", features[1] if stage["kind"] == "projection" and not coeff else _dot(coeff, features), "us"), previous))
            previous = (ident,)
        intervals.append((ident, previous))
    plan = KernelPlan("worker_mla_expanded_fa4", tuple(resources), (group,), tuple(ops))
    result = solve(plan)
    timeline = [dict(stage, duration_us=max(result.intervals[x].end_us for x in end) - result.intervals[start].start_us)
                for stage, (start, end) in zip(stages, intervals, strict=True)]
    return timeline, ([dict(stage=op.label, resource=op.demand.resource, **asdict(result.intervals[op.id]))
                       for op in plan.ops] if trace else None)


def core_stage(stage):
    return stage["kind"] in ("attention", "merge", "prepare", "combine") or (
        stage["kind"] in ("copy", "fill") and stage["segment"] == "history")


def predict(spec, hardware, profile, *, trace=False):
    try:
        c = parse(spec)
    except (KeyError, TypeError, ValueError) as error:
        return dict(status="unsupported", reason=str(error))
    verified = profile.get("verified_boundaries")
    if verified is not None and c.boundary != "kv_update" and c.boundary not in verified.get(c.phase, ()):
        return dict(status="unsupported", reason="the native MLA timing boundary did not pass its holdout")
    boundary = c.boundary
    common = dict(status="estimated", family="mla", execution="vllm_worker", route="flash_attn_mla_expanded",
                  backend="FLASH_ATTN", boundary=boundary, phase=c.phase, qk_dim=QK, value_dim=VALUE,
                  page_size=PAGE, workspace_tokens=c.workspace, profile_id=profile["id"], hardware_profile_id=hardware["id"])
    writer = _dot(profile["services"]["writer"], (1., c.batch * c.query * LATENT_BYTES / 1e6))
    if boundary == "kv_update":
        return dict(common, latency_us=writer, traffic={"kv_write_bytes": c.batch * c.query * LATENT_BYTES},
                    validation_scope="detached_writer_diagnostic")
    try:
        stages, chunks = recipe(c, hardware, profile["gemm_grid"])
    except ValueError as error:
        return dict(status="unsupported", reason=str(error))
    timeline, operations = execute(stages, profile, trace=trace)
    forward = sum(r["duration_us"] for r in timeline)
    core = sum(r["duration_us"] for r in timeline if core_stage(r))
    scope = "native_worker_prefill" if c.workspace == WORKSPACE else "isolated_workspace_control"
    times = dict(core=core, forward_mha=forward, kv_update=writer)
    return dict(common, latency_us=times[boundary], boundary_us=times, history_chunks=chunks, stages=timeline,
                validation_scope=scope, **({"trace": operations} if trace else {}))
