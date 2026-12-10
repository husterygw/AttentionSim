"""Measure frozen B200 cases first, then attribute unmodified forward graph replays."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import vllm
from attention_sim.hardware.loader import digest
from benchmarks.flashinfer.mla import samples
from benchmarks.vllm import dsa_module as bench
from harness.collect.mla_gated import capture, trace, union_us
from harness.native import persist, sha
from harness.validation.dsa_module import encode_values
from harness.validation.mla_eval import verified

BEFORE = (
    "input_proj",
    "index_kw_proj",
    "fused_norm_rope",
    "q_proj",
    "q_absorb",
    "index_q_proj",
    "fused_q",
)
AFTER = ("v_up", "output_proj")


def timeline(case, signatures, folder):
    events = trace(capture(case.run), folder)

    def match(selected, stages):
        expected = [(s, name) for s in stages for name in signatures[s]]
        for event, (s, name) in zip(selected, expected, strict=True):
            if event["name"] != name:
                raise ValueError((s, name, event["name"]))
            event["stage"] = s

    first = sum(len(signatures[s]) for s in BEFORE)
    last = sum(len(signatures[s]) for s in AFTER)
    match(events[:first], BEFORE)
    match(events[-last:], AFTER)
    seen_scan = False
    for e in events[first:-last]:
        name = e["name"].lower()
        if "remap" in name or "sparse_attn_fwd" in name:
            e["stage"] = "sparse_core"
        elif "concatmla" in name:
            e["stage"] = "concat_q"
        elif "logits" in name:
            seen_scan = True
            e["stage"] = "scan"
        elif seen_scan and ("topk" in name or "top_k" in name or "radix" in name):
            e["stage"] = "topk"
        else:
            raise ValueError(("unknown kernel", name))
    if not {"scan", "topk", "concat_q", "sparse_core"} <= {e["stage"] for e in events}:
        raise ValueError("incomplete module trace")
    groups = defaultdict(list)
    for e in events:
        groups[e["stage"]].append(e)
    return events, {s: union_us(v) for s, v in groups.items()}


def collect(lock, out, work):
    lock = verified(lock)
    meta = dict(
        forecast_id=lock["id"],
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=torch.__version__,
        vllm=vllm.__version__,
        fixture=sha(bench.__file__),
        native_source=sha(bench.native.__file__),
        collector=sha(__file__),
    )
    work = work / digest(meta)
    records = []
    with bench.runtime() as cfg, TemporaryDirectory() as tmp:
        op = bench.layer(cfg)
        for r in lock["rows"]:
            b, n = r["shape"]
            dest = work / f"{b}-{n}.json"
            if not dest.exists():
                c = bench.Case(cfg, op, b, n, r["seed"])
                with c.context():
                    calls, args = c.calls()
                    checks = c.verify(args)
                    actual = op.topk_indices_buffer[:b, : min(n, 2048)].cpu().numpy()
                    sel = encode_values(actual)
                    table = encode_values(c.ix.table.cpu().numpy())
                    times = [v for _ in range(3) for v in samples(c.run)]
                    doc = dict(
                        shape=[b, n],
                        selected_ids=sel,
                        page_table=table,
                        samples_us=times,
                        verification=checks,
                    )
                    persist(dest, dict(doc, id=digest(doc)))
                del c, args, calls
            records.append(verified(dest))
            print(b, n, "timed", flush=True)
        for r, a in zip(lock["rows"], records, strict=True):
            b, n = r["shape"]
            c = bench.Case(cfg, op, b, n, r["seed"])
            with c.context():
                calls, operands = c.calls()
                signatures = {
                    s: [e["name"] for e in trace(capture(calls[s]), Path(tmp))]
                    for s in BEFORE + AFTER
                }
                events, stages = timeline(c, signatures, Path(tmp))
                a.pop("id")
                a.update(events=events, stage_us=stages)
            del c, calls, operands
    doc = dict(**meta, rows=records)
    persist(out, dict(doc, id=digest(doc)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ("lock", "out", "work"):
        ap.add_argument(arg, type=Path)
    a = ap.parse_args()
    collect(a.lock, a.out, a.work)
