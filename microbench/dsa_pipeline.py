"""Time independent two-CTA SM100 services. Each paired comparison shares tensors."""
import argparse
import ctypes
from pathlib import Path

import torch

from attention_sim.hardware.loader import digest
from harness.native import persist, sha

MODES = ("empty", "shell", "gather", "compute", "serial", "overlap")
SEED = 28391


class Worker:
    def __init__(self, binary, rows, reuse):
        self.launch = ctypes.CDLL(str(binary.resolve())).launch_probe
        self.launch.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
        self.launch.restype = None
        self.rows = rows
        slots = 2048 if reuse else rows * 2048
        torch.manual_seed(SEED)
        options = dict(device="cuda", dtype=torch.bfloat16)
        self.q = torch.zeros(rows, 128, 576, **options)
        # Exact unit values allow the sum of selected V rows to be verified.
        self.kv = torch.ones(slots, 576, **options)
        self.out = torch.empty(rows, 128, 512, **options)
        base = torch.arange(2048, device="cuda", dtype=torch.int32)[None, :]
        offset = torch.arange(rows, device="cuda", dtype=torch.int32)[:, None]
        self.base = (base + offset * (1 if reuse else 2048)) % slots
        self.ids = self.base.clone()
        self.lengths = torch.empty(rows, device="cuda", dtype=torch.int32)

    def set_length(self, k):
        self.lengths.fill_(k)
        self.ids.copy_(self.base)
        self.ids[:, k:].fill_(-1)

    def run(self, mode):
        self.launch(MODES.index(mode), self.rows, self.kv.shape[0],
                    self.q.data_ptr(), self.kv.data_ptr(), self.ids.data_ptr(),
                    self.lengths.data_ptr(), self.out.data_ptr(), torch.cuda.current_stream().cuda_stream)

    def check(self, mode, k):
        self.out.fill_(-5)
        self.run(mode)
        if mode == "empty":
            value = -5
        elif mode in ("shell", "gather"):
            value = 0
        elif mode == "compute" and k > 128:
            value = ((k + 127) // 128) * 128
        else:
            value = k
        expected = torch.tensor(value, device="cuda", dtype=torch.bfloat16)
        if not torch.all(self.out == expected).item():
            raise ValueError((mode, k, value, self.out.flatten()[:2].tolist()))


def sample(worker, mode, k, evict, counters, tag):
    worker.check(mode, k)
    if counters:
        if evict is not None:
            evict.sum()
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range(tag):
            worker.run(mode)
        torch.cuda.synchronize()
        return []
    graph = torch.cuda.CUDAGraph()
    repeats = 1 if evict is not None else 12
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            worker.run(mode)
    for _ in range(3):
        graph.replay()
    times = []
    for _ in range(11):
        if evict is not None:
            evict.sum()
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 1000 / repeats)
    return times


def verify_addresses(binary):
    """Exercise nonuniform, shuffled KV rows so a gather-address bug is observable."""
    w = Worker(binary, 3, True)
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    values = torch.randint(-2, 3, w.kv.shape, device="cuda", generator=rng)
    w.kv.copy_(values)
    w.base.copy_(torch.stack([torch.randperm(2048, device="cuda", generator=rng)
                              for _ in range(w.rows)]))
    for k in (1, 127, 128, 129, 1024, 2048):
        w.set_length(k)
        ref = values[w.ids[:, :k].long(), :512].sum(1).to(w.out.dtype)
        for mode in ("serial", "overlap"):
            w.run(mode)
            if not torch.all(w.out == ref[:, None, :]).item():
                raise ValueError(("shuffled KV reference mismatch", mode, k))


def collect(binary, counters=False):
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor, device.multi_processor_count) != (10, 0, 148):
        raise ValueError("this calibration suite requires the 148-SM B200")
    evict = torch.randn(96 * 1024**2, device="cuda")
    records = []
    for rows in (1, 37, 73, 74, 75, 148):
        for reuse in ((True, False) if rows == 74 else (True,)):
            w = Worker(binary, rows, reuse)
            for k in ([1, 128, 129, 256, 512, 897, 1024, 2048] if rows == 74 else [128]):
                w.set_length(k)
                modes = MODES if k == 128 and reuse else MODES[2:]
                for mode in modes:
                    for cold in ((False, True) if rows == 74 and k == 1024 else (False,)):
                        if counters and not (rows == 74 and k == 1024):
                            continue
                        tag = f"pipe_{mode}_{int(reuse)}_{int(cold)}"
                        times = sample(w, mode, k, evict if cold else None, counters, tag)
                        records.append(dict(rows=rows, valid=k, reuse=reuse, cold=cold,
                                            mode=mode, samples_us=times))
            print(rows, reuse, flush=True)
    return dict(device=device.name, sm=device.multi_processor_count, uuid=str(device.uuid),
                seed=SEED, source=sha(Path(__file__).parent/"cuda/dsa/pipeline.cu"),
                binary=sha(binary), rows=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binary", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--counters", action="store_true")
    args = p.parse_args()
    verify_addresses(args.binary)
    doc = collect(args.binary, args.counters)
    if not args.counters:
        persist(args.out, dict(doc, id=digest(doc)))
