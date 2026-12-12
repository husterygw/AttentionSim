"""Resource execution for the SM100 head-128 FlashMLA prepared sparse core."""

from dataclasses import asdict, dataclass
from math import ceil

import numpy as np

from attention_sim.hardware.loader import read_profile
from attention_sim.hardware.resource import load_resource, stream_rate
from attention_sim.memory.cache import RegionCache
from attention_sim.paths.dsa.gather_layout import locality
from attention_sim.paths.dsa.geometry import CAPACITY, HEADS, QK, TILE, VALUE, inspect_dsa_core
from attention_sim.solvers.events import EventClock, SharedBytes, admit_rows

CLUSTER_CTAS = 2
BUFFERS = 2
LATENT_BYTES = QK * 2
QK_WEIGHT = QK / (QK + VALUE)


def load_sparse_profile(hardware, path=None):
    profile = read_profile("dsa_resource.json", path)
    if (profile["schema"], profile["device"], profile["base_id"]) != (1, "b200", hardware["id"]):
        raise ValueError("expected a sparse profile bound to this B200 resource profile")
    return profile


class LatentCache:
    """Protected warm rows plus a byte-capacity streaming cache shared by K and V."""

    def __init__(self, rows, retained_bytes, capacity, *, warm):
        ids, counts = np.unique(np.concatenate(rows), return_counts=True)
        self.unique_bytes = ids.size * LATENT_BYTES
        limit = retained_bytes // LATENT_BYTES if warm else 0
        self.singleton = ids[:0]
        self.singleton_miss = 0.
        reserved = min(limit, ids.size)
        if limit >= ids.size:
            self.retained = ids
        elif limit:
            reused = counts > 1
            hot = ids[reused]
            if hot.size > limit:
                self.retained = np.sort(hot[np.argsort(-counts[reused], kind="stable")[:limit]])
            else:
                self.retained = hot
                self.singleton = ids[~reused]
                self.singleton_miss = 1 - (limit-hot.size)/self.singleton.size
        else:
            self.retained = ids[:0]
        self.resident = RegionCache(capacity - reserved * LATENT_BYTES)
        self.all_warm = self.retained.size == ids.size
        self.pending, self.fills = {}, {}
        self.next_fill = 0

    def request(self, ids):
        if self.all_warm:
            return (), (), 0.
        streaming = 0.
        if self.singleton.size:
            # Spread the warm residual capacity across equally reused rows.
            # Physical ordering alone must not choose arbitrary cache winners.
            index = np.minimum(np.searchsorted(self.singleton, ids), self.singleton.size - 1)
            single = self.singleton[index] == ids
            streaming = np.count_nonzero(single) * self.singleton_miss
            ids = ids[~single]
        if self.retained.size:
            locations = np.minimum(np.searchsorted(self.retained, ids), self.retained.size - 1)
            ids = ids[self.retained[locations] != ids]
        misses, dependencies = [], set()
        for key in ids.tolist():
            if key in self.resident.resident:
                self.resident.read(key, LATENT_BYTES)
            elif key in self.pending:
                dependencies.add(self.pending[key])
            else:
                misses.append(key)
        return tuple(misses), tuple(dependencies), streaming * LATENT_BYTES

    def begin(self, ids):
        fill = []
        index = self.next_fill
        self.next_fill += 1
        self.fills[index] = fill
        for key in ids:
            self.resident.request(key, LATENT_BYTES)
            self.pending[key] = index
        return index

    def end(self, index, ids):
        for key in ids:
            del self.pending[key]
            self.resident.complete(key)
        for callback in self.fills.pop(index):
            callback()


@dataclass
class Tile:
    index: int
    k_ready: bool = False
    v_ready: bool = False
    v_can_issue: bool = False
    fill_done: bool = False
    v_returned: bool = False
    v_bytes: float = 0.0
    softmax_ready: bool = False


class SparseRow:
    """Lower only the two in-flight tiles that can own row-local buffers."""

    def __init__(self, execution, index, ids, release):
        self.device = execution
        self.index = index
        self.ids = ids
        self.release = release
        self.steps = ceil(len(ids) / TILE)
        self.next_copy = self.next_v = self.next_qk = self.next_pv = 0
        self.v_busy = self.tensor_busy = False
        self.first_miss = True
        self.tiles = {}
        self.device.later(self, None, "shell_q_tmem", execution.setup_us, self.copy)

    def copy(self):
        if self.next_copy == self.steps or self.next_copy > self.next_qk + 1:
            return
        i = self.next_copy
        tile = self.tiles[i] = Tile(i)
        self.next_copy += 1
        self.device.gather(self, tile, self.ids[i*TILE:(i+1)*TILE])

    def issue_v(self):
        tile = self.tiles.get(self.next_v)
        if (self.v_busy or self.next_v >= self.next_pv + BUFFERS
                or tile is None or not tile.v_can_issue):
            return
        self.v_busy = True

        def on_return():
            self.v_busy = False
            self.next_v += 1
            tile.v_returned = True
            self.v_ready(tile)
            self.issue_v()

        self.device.submit(self, tile, self.device.l2, "l2_gather4_v", tile.v_bytes, on_return)

    def v_ready(self, tile):
        tile.v_ready = tile.v_returned and tile.fill_done
        self.compute()

    def compute(self):
        if self.tensor_busy:
            return
        # The pinned warp issues QK(i+1) before PV(i). Online(i) can run
        # while that next QK is in flight. TMEM scores remain live until PV.
        qk = self.tiles.get(self.next_qk)
        pv = self.tiles.get(self.next_pv)
        if self.next_qk < min(self.next_pv + BUFFERS, self.steps):
            if qk is not None and qk.k_ready:
                self.tensor_busy = True
                self.device.later(self, qk, "qk", self.device.qk_us, lambda: self.qk_done(qk))
                # The K producer reuses the 192-channel partition after its
                # corresponding QK partial GEMM signals the native barrier.
                self.device.clock.after(self.device.qk_us * (192 / QK), self.copy)
        elif pv is not None and pv.v_ready and pv.softmax_ready:
            self.tensor_busy = True
            self.device.later(self, pv, "pv", self.device.pv_us, lambda: self.pv_done(pv))

    def qk_done(self, tile):
        self.next_qk += 1
        self.tensor_busy = False
        self.device.later(self, tile, "online_softmax", self.device.softmax_us,
                          lambda: self.softmax_done(tile))
        self.compute()

    def softmax_done(self, tile):
        tile.softmax_ready = True
        self.compute()

    def pv_done(self, tile):
        del self.tiles[tile.index]
        self.next_pv += 1
        self.tensor_busy = False
        if self.next_pv == self.steps:
            self.device.later(self, None, "epilogue_tmem_release", self.device.epilogue_us, self.release)
        else:
            self.issue_v()
            self.compute()


class SparseExecution:
    def __init__(self, rows, hardware, profile, *, warm, trace):
        p = profile["services"]
        sm = hardware["inventory"]["sm_count"]
        self.slots = sm // CLUSTER_CTAS
        self.packet = LATENT_BYTES * TILE
        self.clock = EventClock()
        self.l2_rate = stream_rate(hardware, "l2", 32768, sm)
        self.hbm_rate = stream_rate(hardware, "hbm", 32768, sm)
        self.l2 = SharedBytes(self.clock, self.l2_rate, p["gather_bytes_per_cluster_us"])
        self.hbm = SharedBytes(self.clock, self.hbm_rate, stream_rate(hardware, "hbm", 32768, 2))
        self.cache = LatentCache(rows, p["retained_kv_bytes"], hardware["inventory"]["l2_bytes"], warm=warm)
        self.hbm_prefix = p["hbm_prefix_fraction"]
        self.layout_extra = p["layout_extra"]
        self.hbm_scatter = p.get("hbm_scatter_extra", 0.)
        layout_model = profile.get("layout_model")
        self.grouped_layout = layout_model in ("gather4_groups", "gather4_k_ready")
        self.warp_locality = hardware.get("warp_locality", False)
        self.k_layout_dependency = layout_model == "gather4_k_ready"
        self.first_miss_us = p.get("first_miss_us", 0.)
        self.launch_us = p["launch_us"]
        self.qk_us = p["tensor_tile_us"] * QK_WEIGHT
        self.pv_us = p["tensor_tile_us"] * (1 - QK_WEIGHT)
        self.softmax_us = HEADS * TILE * self.slots / p["soft_scores_per_us"]
        fill = min(1., max(0.5, len(rows) / self.slots))
        saving = (1 - fill) * p["single_wave_fill_us"]
        # The paired fill control includes barriers and first tensor work. Only
        # its residual is charged alongside the separately modeled phases.
        k_return = self.packet / min(p["gather_bytes_per_cluster_us"], self.l2_rate / self.slots)
        fill_residual = max(0., p["first_fill_us"] - p["tensor_tile_us"] - k_return - saving)
        # The shell probe combines Q load and epilogue. Divide that service by
        # their byte weights until they have independent controls.
        self.epilogue_us = p["shell_us"] * (1 - QK_WEIGHT)
        self.setup_us = p["shell_us"] - self.epilogue_us + fill_residual
        self.hbm_bytes = self.kv_bytes = self.indices_bytes = 0
        self.scattered_l2 = self.scattered_hbm = 0.
        self.k_layout_wait_us = 0.
        self.trace = [] if trace else None

    def later(self, row, tile, stage, duration, callback):
        self.record(row, tile, stage, self.clock.time, self.clock.time + duration)
        self.clock.after(duration, callback)

    def record(self, row, tile, stage, start, stop):
        if self.trace is not None:
            self.trace.append(dict(row=row.index, tile=tile.index if tile else None, stage=stage,
                                   start_us=start + self.launch_us, end_us=stop + self.launch_us))

    def submit(self, row, tile, server, step, amount, done):
        start = self.clock.time

        def complete():
            self.record(row, tile, step, start, self.clock.time)
            done()

        server.submit(amount, complete)

    def gather(self, row, tile, ids):
        # Both operand reads see the same latent fill. A second cluster that
        # selects a row with a fill in flight waits on it without issuing HBM.
        misses, dependencies, streaming_bytes = self.cache.request(ids)
        hbm_bytes = len(misses) * LATENT_BYTES + streaming_bytes
        self.hbm_bytes += hbm_bytes
        self.kv_bytes += len(ids) * 2 * (QK + VALUE)
        index = TILE * 4
        self.indices_bytes += 2 * index
        payload = len(ids) * 2 * (QK + VALUE)
        if self.grouped_layout:
            scatter = max(locality(ids))
            if self.warp_locality:
                # A warp is contiguous only if every valid lane advances one row.
                gaps = np.flatnonzero(np.diff(ids) != 1)
                scatter = len(set(gaps[gaps % 32 != 31] // 32)) / ((len(ids) + 31) // 32)
            # Cache hits can merge L2 service across adjacent gather4 steps.
            # On a fill, charge that loss to the HBM wait instead of both tiers.
            hit_fraction = max(0., 1 - hbm_bytes / (len(ids) * LATENT_BYTES))
        else:
            near = np.count_nonzero(np.abs(np.diff(ids)) <= 8) / max(1, len(ids) - 1)
            scatter = 1 - near
            hit_fraction = 1.
        self.scattered_l2 += payload * hit_fraction * scatter
        self.scattered_hbm += hbm_bytes * scatter
        prefix = hbm_bytes * self.hbm_prefix
        tail = hbm_bytes - prefix
        tile.v_bytes = len(ids) * 2 * VALUE + index
        k_amount = len(ids) * LATENT_BYTES + index
        pending = set(dependencies)
        gate = not prefix
        own_fill = self.cache.begin(misses) if misses else None
        tile.fill_done = not tail
        prefix_start = prefix_elapsed = 0.

        def fill_complete():
            if own_fill is not None:
                self.cache.end(own_fill, misses)
            tile.fill_done = True
            row.v_ready(tile)

        def l2_copy():
            if pending or not gate:
                return

            def k_done():
                def publish_k():
                    tile.k_ready = True
                    row.compute()

                if self.k_layout_dependency and prefix_elapsed and scatter:
                    # The prefix already reflects the active HBM demand of
                    # this tile. Model the measured extra K-ready service at
                    # that dependency, where it can overlap unrelated work.
                    wait = prefix_elapsed * scatter * self.hbm_scatter / self.hbm_prefix
                    self.k_layout_wait_us += wait
                    self.later(row, tile, "k_layout_ready", wait, publish_k)
                else:
                    publish_k()

            tile.v_can_issue = True
            self.submit(row, tile, self.l2, "l2_gather4_k", k_amount, k_done)
            row.issue_v()

        def ready_prefix():
            nonlocal gate, prefix_elapsed
            prefix_elapsed = self.clock.time - prefix_start
            if tail:
                self.submit(row, tile, self.hbm, "hbm_fill_tail", tail, fill_complete)
            else:
                fill_complete()
            gate = True
            l2_copy()

        def ready_dependency(dependency):
            pending.remove(dependency)
            l2_copy()

        for dependency in dependencies:
            self.cache.fills[dependency].append(lambda dependency=dependency: ready_dependency(dependency))
        if prefix:
            def issue_fill():
                nonlocal prefix_start
                prefix_start = self.clock.time
                self.submit(row, tile, self.hbm, "hbm_fill_prefix", prefix, ready_prefix)

            if row.first_miss:
                row.first_miss = False
                self.later(row, tile, "hbm_gather_startup", self.first_miss_us, issue_fill)
            else:
                issue_fill()
        else:
            l2_copy()


def execute_sparse(rows, hardware, profile, *, warm=True, trace=False):
    if not rows or any(not 0 < len(ids) <= CAPACITY for ids in rows):
        raise ValueError("sparse execution needs between one and 2048 selected IDs per row")
    execution = SparseExecution(rows, hardware, profile, warm=warm, trace=trace)
    left = set(range(len(rows)))

    def start(index, ids, admission):
        def release():
            left.remove(index)
            admission()
        SparseRow(execution, index, ids, release)

    elapsed = admit_rows(execution.clock, rows, execution.slots, start)
    if left:
        raise RuntimeError(f"sparse pipeline stalled with {len(left)} unfinished rows")
    issued = sum(ceil(len(ids) / TILE) * TILE for ids in rows)
    # Apply measured exposed layout service as a kernel-level wait. Changing
    # wire work in the event queue would create artificial, sometimes negative,
    # layout latency changes by breaking otherwise identical transfer cohorts.
    layout_us = (execution.scattered_l2 / execution.l2_rate) * execution.layout_extra
    if not execution.k_layout_dependency:
        layout_us += (execution.scattered_hbm / execution.hbm_rate) * execution.hbm_scatter
    if execution.trace is not None and layout_us:
        stop = elapsed + execution.launch_us
        execution.trace.append(dict(row=None, tile=None, stage="exposed_layout_wait",
                                    start_us=stop, end_us=stop+layout_us))
    # Hardware counter comparisons use L2 read payload only. Output writes
    # and the implicit per-row length word are accounted for separately.
    q_bytes = len(rows) * HEADS * QK * 2
    return dict(
        attention_us=elapsed + execution.launch_us + layout_us,
        cluster_count=execution.slots, peak_clusters=min(execution.slots, len(rows)),
        group_ctas=CLUSTER_CTAS, kv_buffers_per_cluster=BUFFERS,
        selected_pairs=sum(map(len, rows)), issued_pairs=issued,
        tensor_flops=2 * HEADS * issued * (QK + VALUE),
        kv_requested_bytes=execution.kv_bytes, index_requested_bytes=execution.indices_bytes + len(rows)*4,
        l2_requested_bytes=execution.kv_bytes + execution.indices_bytes + q_bytes + len(rows)*4,
        hbm_kv_read_bytes=execution.hbm_bytes, unique_kv_bytes=execution.cache.unique_bytes,
        output_bytes=len(rows) * HEADS * (VALUE*2 + 8),
        exposed_layout_service_us=layout_us,
        **({"k_layout_ready_service_sum_us": execution.k_layout_wait_us} if execution.k_layout_dependency else {}),
        shared_service_us=dict(l2=execution.l2.busy_us, hbm=execution.hbm.busy_us),
        peak_active_transfers=dict(l2=execution.l2.peak_active, hbm=execution.hbm.peak_active),
        resource_bounds_us=dict(
            tensor=(issued/TILE) * (execution.qk_us + execution.pv_us) / execution.slots,
            softmax=(issued/TILE) * execution.softmax_us / execution.slots,
            l2=(execution.kv_bytes + execution.indices_bytes) / execution.l2_rate,
            hbm=execution.hbm_bytes / execution.hbm_rate,
        ),
        **({"trace": execution.trace} if trace else {}),
    )


def predict_sparse(spec, hardware, options, *, profile_path=None, services=None):
    defaults = dict(family="dsa", dtype="bf16", phase="prefill", boundary="core", layout="paged",
                    q_heads=HEADS, cache_dtype="bf16", page_size=64, top_k=CAPACITY)
    result = dict(family="dsa", phase="prefill", boundary="core", route="sparse_mqa", model=options.model)
    if set(spec) - defaults.keys() - {"requests"} or any(spec.get(k, v) != v for k, v in defaults.items()):
        return dict(result, status="unsupported", reason="requires prepared paged BF16 head-128 DSA prefill")
    try:
        geometry = inspect_dsa_core(spec["requests"])
    except (ValueError, TypeError, KeyError) as error:
        return dict(result, status="unsupported", reason=str(error))
    batch = len(spec["requests"])
    n = spec["requests"][0]["query_tokens"]
    selection = "explicit"
    if geometry.physical_rows is None:
        selection = "ordered_causal_suffix"
        # Disjoint request allocations. Beyond top-k retain the most recent keys.
        physical = np.arange(batch*n, dtype=np.int32)
        rows = tuple(physical[b*n + max(0, i+1-CAPACITY):b*n+i+1] for b in range(batch) for i in range(n))
    else:
        rows = tuple(row for request in geometry.physical_rows for row in request)
    if options.service_scale:
        raise ValueError("service scales are only supported by the fixed dense model")
    resource_profile = load_resource(hardware) if services is None else services[0]
    profile = load_sparse_profile(resource_profile, profile_path) if services is None else services[1]
    p = profile["services"]
    mapping = p["map_one_us"] + (batch*n - 1) / p["map_rows_per_us"]
    details = execute_sparse(rows, dict(resource_profile, warp_locality=True), profile, trace=options.trace)
    attention = details["attention_us"]
    work = asdict(geometry.work)
    if work["unique_kv_bytes"] is None:
        work["unique_kv_bytes"] = batch*n*LATENT_BYTES
    return dict(
        result, status="estimated", profile_id=profile["id"], selection=selection,
        latency_us=mapping+attention, core_us=mapping+attention,
        service_us=dict(mapping=mapping, attention=attention), composition_us=0.,
        geometry=dict(batch=batch, query_per_request=n, selected_pairs=work["valid_pairs"],
                      near_slot_fraction=geometry.near_slot_fraction, output_shape=[batch*n, HEADS, VALUE]),
        work=work, attention_resources=details,
    )
