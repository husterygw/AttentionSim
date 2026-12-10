"""Fixed issued work: change physical KV reuse while preserving attention values."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest, read_profile
from attention_sim.microarch import dsa_portable
from harness.native import persist, sha
from harness.validation.mla_eval import verified


def layout(rows, k, private, shuffled):
    slot = np.broadcast_to(np.arange(k, dtype=np.int32), (rows, k)).copy()
    if shuffled:
        slot = np.random.default_rng(913).permuted(slot, axis=1)
    if private:
        slot += np.arange(rows, dtype=np.int32)[:, None] * k
    return slot


def freeze():
    profile = read_profile("dsa_portable.json")
    source = profile["targets"]["b200"]
    cases = []
    for rows in (40, 74, 148):
        for k in (512, 1024, 2048):
            for private in (False, True):
                for shuffled in (False, True):
                    slot = layout(rows, k, private, shuffled)
                    near = float(np.mean(np.abs(np.diff(slot, axis=1)) <= 8))
                    distinct = int(np.unique(slot).size)
                    targets = {}
                    for sku, target in profile["targets"].items():
                        result = dsa_portable.simulate(
                            [k] * rows,
                            distinct,
                            near,
                            source,
                            target,
                            profile["parameters"],
                        )
                        targets[sku] = {
                            s: result[s]
                            for s in (
                                "attention_us",
                                "fused_dram_bytes",
                                "fused_l2_bytes",
                            )
                        }
                    cases.append(
                        dict(
                            rows=rows,
                            k=k,
                            private=private,
                            shuffled=shuffled,
                            targets=targets,
                        )
                    )
    doc = dict(
        cases=cases, profile_id=profile["id"], model_sha=sha(dsa_portable.__file__)
    )
    return dict(doc, id=digest(doc))


def collect(path):
    import torch
    from benchmarks.vllm.dsa_prefill_core import sample
    from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

    frozen = verified(path)
    if torch.cuda.get_device_name() != "NVIDIA B200" or frozen["model_sha"] != sha(
        dsa_portable.__file__
    ):
        raise ValueError("expected B200 and frozen model")
    records = []
    geometry = None
    for f in frozen["cases"]:
        rows, k = f["rows"], f["k"]
        if geometry != (rows, k):
            torch.manual_seed(772)
            opts = dict(dtype=torch.bfloat16, device="cuda")
            q = torch.randn(rows, 128, 576, **opts)
            payload = torch.randn(k, 576, **opts)
            cache = payload.repeat(rows, 1).view(-1, 1, 576)
            counts = torch.full((rows,), k, device="cuda", dtype=torch.int32)
            ids = torch.full((rows, 1, 2048), -1, device="cuda", dtype=torch.int32)
            ref = ((q[0, 0].float() @ payload.float().T) * 576**-0.5).softmax(
                -1
            ) @ payload[:, :512].float()
            geometry = rows, k
        slots = layout(rows, k, f["private"], f["shuffled"])
        ids[:, 0, :k].copy_(torch.from_numpy(slots))

        def run():
            return flash_mla_sparse_fwd(q, cache, ids, 576**-0.5, topk_length=counts)[0]

        torch.testing.assert_close(run()[0, 0].float(), ref, rtol=0.05, atol=0.012)
        samples = sample(run)
        records.append(
            dict(
                rows=rows,
                k=k,
                private=f["private"],
                shuffled=f["shuffled"],
                samples_us=samples,
                measured_us=median(samples),
            )
        )
    doc = dict(
        rows=records,
        forecast_id=frozen["id"],
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        collector=sha(__file__),
        boundary="fused only",
        workload="identical per-row latent values",
    )
    return dict(doc, id=digest(doc))


def score(lock, measurement):
    frozen, actual = verified(lock), verified(measurement)
    if actual["forecast_id"] != frozen["id"]:
        raise ValueError("wrong memory intervention forecast")
    rows = {}
    for forecast, measured in zip(frozen["cases"], actual["rows"], strict=True):
        key = tuple(forecast[k] for k in ("rows", "k", "private", "shuffled"))
        if (
            key != tuple(measured[k] for k in ("rows", "k", "private", "shuffled"))
            or key in rows
        ):
            raise ValueError("memory case mismatch")
        rows[key] = (
            forecast["targets"]["b200"]["attention_us"],
            measured["samples_us"],
        )
    comparisons = []
    for (n, k, private, shuffled), (pred, samples) in rows.items():
        if private:
            continue
        other, values = rows[n, k, True, shuffled]
        a, b = median(samples), median(values)
        tolerance = max(
            0.03 * min(a, b),
            3 * max(median(abs(t - median(v)) for t in v) for v in (samples, values)),
        )

        def sign(delta):
            return int(delta > tolerance) - int(delta < -tolerance)

        comparisons.append(
            dict(
                rows=n,
                k=k,
                shuffled=shuffled,
                observed_delta_us=b - a,
                predicted_delta_us=other - pred,
                noise_us=tolerance,
                observed=sign(b - a),
                predicted=sign(other - pred),
            )
        )
    decisive = [p for p in comparisons if p["observed"]]
    doc = dict(
        forecast_id=frozen["id"],
        measurement_id=actual["id"],
        pairs=comparisons,
        decisive=len(decisive),
        correct=sum(p["predicted"] == p["observed"] for p in decisive),
    )
    return dict(doc, id=digest(doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "collect", "score"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--measurement", type=Path)
    a = parser.parse_args()
    if a.action == "score":
        persist(a.out, score(a.lock, a.measurement))
    else:
        persist(a.out, freeze() if a.action == "freeze" else collect(a.lock))
