"""AB19/20 stage calibration, blind prediction, and device scoring."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from harness.validation.evidence import matches_forecast
from harness.native import persist, sha
from attention_sim.hardware.loader import digest
from attention_sim.paths.deepseek_v4.prepared_compressor import predict
from harness.validation.v4_decode import ROOT, SUITE


def build(raw):
    data = json.loads(raw.read_text())
    ratios = {}
    for ratio in (4, 128):
        rows = [r for r in data["samples"] if r["ratio"] == ratio]
        empty = [r for r in rows if not r["commits"]]
        active = [r for r in rows if r["commits"] == 1]
        p = {
            "save_us": median(median(r["save_us"]) for r in rows),
            "empty_us": median(median(r["commit_us"]) for r in empty),
            "active_us": median(median(r["commit_us"]) for r in active),
        }
        if ratio == 128:
            p["empty_us"] = median(empty[0]["commit_us"])
            p["guard_us_per_token"] = (
                median(empty[-1]["commit_us"]) - p["empty_us"]
            ) / (empty[-1]["tokens"] - 1)
            many = [r for r in rows if r["commits"] >= 23]
            p["read_us_per_byte"] = median(
                (median(r["commit_us"]) - p["active_us"]) / (r["commits"] * 128 * 4096)
                for r in many
            )
        ratios[str(ratio)] = p
    body = {
        "kind": "v4_main_compressor",
        "device": "b200",
        "ratios": ratios,
        "probe_sha256": sha(raw),
    }
    return dict(body, id=digest(body))


def spec(v, req, mode):
    return {
        "family": "deepseek_v4",
        "boundary": "compressor",
        "variant": v,
        "execution": mode,
        "requests": [
            {"id": str(i), "past_tokens": p, "query_tokens": q}
            for i, (p, q) in enumerate(req)
        ],
    }


def freeze():
    cases = []
    archived = json.loads(SUITE.read_text())["cases"]
    for v in ("hca", "csa"):
        r = 128 if v == "hca" else 4
        for mode in ("full", "eager_device"):
            for b in (2, 4, 8, 16, 32, 64, 128):
                for req in [
                    [(r - 1 if i < j else r - 2, 1) for i in range(b)]
                    for j in (0, b // 2, b)
                ]:
                    cases.append(spec(v, req, mode))
            for q in (3, 16, 65, 129, 257):
                cases.append(spec(v, [(r - 2, q), (2 * r - 1, max(1, q // 2))], mode))
            for a in archived:
                if (
                    a["source"] == "archive"
                    and max(a["past"]) <= 2048
                    and len(a["past"]) in (2, 8, 32)
                ):
                    cases.append(spec(v, [(p, 1) for p in a["past"]], mode))
    unique = {digest(c): c for c in cases}
    return {
        "cases": [{"spec": s, "prediction": predict(s)} for s in unique.values()],
        "model_sha256": sha(ROOT / "attention_sim/paths/deepseek_v4/prepared_compressor.py"),
    }


def measure(lock, make_lock=freeze):
    import torch
    import vllm
    from benchmarks.vllm.v4_compressor import Case
    from harness.collect.v4_decode import sample
    from harness.collect.mla_gated import capture, trace
    from tempfile import TemporaryDirectory

    f = json.loads(lock.read_text())
    if (
        f != make_lock()
        or vllm.__version__ != "0.32.0"
        or torch.cuda.get_device_name() != "NVIDIA B200"
    ):
        raise ValueError("frozen predictions or platform mismatch")
    rows = []
    with torch.inference_mode(), TemporaryDirectory() as tmp:
        for i, item in enumerate(f["cases"]):
            s = item["spec"]
            full = s["execution"] == "full"
            c = Case(
                128 if s["variant"] == "hca" else 4,
                [(r["past_tokens"], r["query_tokens"]) for r in s["requests"]],
            )
            fn = lambda: c.run(full)
            err = c.verify()
            if full:
                samples = sample(fn)
            else:
                samples = []
                for _ in range(7):
                    start, end = (
                        torch.cuda.Event(enable_timing=True) for _ in range(2)
                    )
                    torch.cuda._sleep(12000000)
                    start.record()
                    fn()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) * 1000)
            events = trace(capture(fn), Path(tmp))
            expect = (
                1
                if not full and c.ratio == 128 and all(d < 0 for d in c.dest)
                else 2 + (c.ratio == 128)
            )
            if len(events) != expect:
                raise ValueError([e["name"] for e in events])
            rows.append(
                {
                    "case": digest(s),
                    "samples_us": samples,
                    "kernels": [e["name"].split("<")[0][:180] for e in events],
                    "max_abs_after_quant": err,
                }
            )
    return {
        "lock_sha256": sha(lock),
        "device": torch.cuda.get_device_name(),
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "rows": rows,
    }


def score(lock, raw, make_lock=freeze):
    f = json.loads(lock.read_text())
    obs = json.loads(raw.read_text())
    if not matches_forecast(f, make_lock()) or obs["lock_sha256"] != sha(lock):
        raise ValueError("lock mismatch")
    groups = {}
    for c, o in zip(f["cases"], obs["rows"], strict=True):
        s = c["spec"]
        if digest(s) != o["case"]:
            raise ValueError("unpaired observation")
        key = (
            s["variant"]
            + "_"
            + s["execution"]
            + (
                "_decode"
                if all(r["query_tokens"] == 1 for r in s["requests"])
                else "_chunk"
            )
        )
        groups.setdefault(key, []).append(
            100 * abs(c["prediction"]["latency_us"] / median(o["samples_us"]) - 1)
        )
    return {
        k: dict(
            n=len(g),
            p50=float(np.percentile(g, 50)),
            p90=float(np.percentile(g, 90)),
            worst=max(g),
        )
        for k, g in groups.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["build", "freeze", "measure", "score"])
    p.add_argument("out", type=Path)
    p.add_argument(
        "--lock", type=Path, default=ROOT / "reports/b200/v4/compressor_frozen.json"
    )
    a = p.parse_args()
    raw = ROOT / "data/raw/b200/v4"
    persist(
        a.out,
        {
            "build": lambda: build(raw / "compressor_probes.json"),
            "freeze": freeze,
            "measure": lambda: measure(a.lock),
            "score": lambda: score(a.lock, raw / "compressor_holdout.json"),
        }[a.action](),
    )
