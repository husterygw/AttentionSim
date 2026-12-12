"""Blind matched private/shared address interventions for the prepared DSA sparse core."""

import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
from attention_sim.hardware.loader import digest, read_profile
from attention_sim.paths.dsa.reuse import predict, exposed_service
from harness.native import persist, sha
from harness.scoring import summary
from harness.validation.delta import ROOT
from harness.validation.dsa_portable_memory import layout

RAW = ROOT / "data/raw/b200/dsa"
LOCK = ROOT / "reports/b200/dsa/reuse_frozen.json"


def build():
    file = RAW / "reuse_probes.json"
    rows = json.loads(file.read_text())["rows"]
    hw = read_profile("dsa_portable.json")["targets"]["b200"]
    points = {}
    for r in rows:
        points.setdefault((r["rows"], r["k"]), {})[r["private"]] = median(
            r["stages"]["overlap"]
        )
    observed = np.array([v[True] - v[False] for v in points.values()])

    def fit(share):
        delta = np.array(
            [
                exposed_service(n, k, n * k, hw, share, 1)
                - exposed_service(n, k, k, hw, share, 1)
                for n, k in points
            ]
        )
        frac = float(np.clip(delta @ observed / (delta @ delta), 0.0, 1.0))
        return float(np.mean((frac * delta - observed) ** 2)), float(share), frac

    _, share, frac = min(fit(s) for s in np.arange(0.01, 1.0, 0.001))
    body = dict(
        kind="dsa_physical_reuse",
        source=sha(file),
        resident_fraction=share,
        exposed_fraction=frac,
    )
    return dict(body, id=digest(body))


def freeze():
    cases = []
    for n in (35, 69, 112, 145):
        for k in (448, 896, 1344, 1792):
            for private in (False, True):
                for shuffled in (False, True):
                    s = dict(
                        family="dsa",
                        boundary="physical_sparse_core",
                        rows=n,
                        valid_keys=k,
                        distinct_kv_rows=n * k if private else k,
                        shuffled=shuffled,
                    )
                    cases.append(
                        dict(
                            rows=n,
                            k=k,
                            private=private,
                            shuffled=shuffled,
                            prediction=predict(s),
                        )
                    )
    return dict(
        cases=cases,
        model_sha256=sha(ROOT / "attention_sim/paths/dsa/reuse.py"),
        noise_rule="max(0.25us, 3% of shared median, 3*MAD each group); report all and decisive",
    )


def measure():
    import torch, vllm
    from benchmarks.vllm.dsa_prefill_core import sample
    from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

    f = json.loads(LOCK.read_text())
    if f != freeze() or torch.cuda.get_device_name() != "NVIDIA B200":
        raise ValueError("platform or forecast changed")
    records = []
    geometry = None
    for c in f["cases"]:
        n, k = c["rows"], c["k"]
        if geometry != (n, k):
            torch.manual_seed(109)
            args = dict(device="cuda", dtype=torch.bfloat16)
            q = torch.randn(n, 128, 576, **args)
            payload = torch.randn(k, 576, **args)
            cache = payload.repeat(n, 1).view(-1, 1, 576)
            ids = torch.full((n, 1, 2048), -1, device="cuda", dtype=torch.int32)
            counts = torch.full((n,), k, device="cuda", dtype=torch.int32)
            geometry = (n, k)
        ids[:, 0, :k].copy_(torch.from_numpy(layout(n, k, c["private"], c["shuffled"])))

        def run():
            return flash_mla_sparse_fwd(q, cache, ids, 576**-0.5, topk_length=counts)[0]

        out = run()
        for i, h in ((0, 0), (n - 1, 127)):
            ref = ((q[i, h].float() @ payload.float().T) * 576**-0.5).softmax(
                -1
            ) @ payload[:, :512].float()
            torch.testing.assert_close(out[i, h].float(), ref, rtol=0.05, atol=0.012)
        records.append(
            dict(
                rows=n,
                k=k,
                private=c["private"],
                shuffled=c["shuffled"],
                samples_us=sample(run),
            )
        )
    return dict(
        rows=records,
        lock_sha256=sha(LOCK),
        device=torch.cuda.get_device_name(),
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        vllm=vllm.__version__,
        torch=torch.__version__,
    )


def score():
    f = json.loads(LOCK.read_text())
    raw = json.loads((RAW / "reuse_holdout.json").read_text())
    if f != freeze() or raw["lock_sha256"] != sha(LOCK):
        raise ValueError("forecast mismatch")
    groups = {}
    by_pair = {}
    for c, r in zip(f["cases"], raw["rows"], strict=True):
        if any(c[k] != r[k] for k in ("rows", "k", "private", "shuffled")):
            raise ValueError("unpaired shape")
        t = median(r["samples_us"])
        pred = c["prediction"]["latency_us"]
        mad = median(abs(t - v) for v in r["samples_us"])
        by_pair.setdefault((c["rows"], c["k"], c["shuffled"]), {})[c["private"]] = (
            pred,
            t,
            mad,
        )
        groups.setdefault("private" if c["private"] else "shared", []).append(
            dict(predicted_us=pred, actual_us=t)
        )
    pairs = []
    for (n, k, order), v in by_pair.items():
        a, b = v[False], v[True]
        noise = max(0.25, 0.03 * a[1], 3 * a[2], 3 * b[2])

        def sign(x):
            return int(x > noise) - int(x < -noise)

        pairs.append(
            dict(
                rows=n,
                k=k,
                shuffled=order,
                predicted_delta_us=b[0] - a[0],
                measured_delta_us=b[1] - a[1],
                noise_us=noise,
                predicted=sign(b[0] - a[0]),
                observed=sign(b[1] - a[1]),
            )
        )
    decisive = [r for r in pairs if r["observed"]]
    return dict(
        by_layout={k: summary(v) for k, v in groups.items()},
        pairs=pairs,
        decisive=len(decisive),
        decisive_correct=sum(r["observed"] == r["predicted"] for r in decisive),
        correct=sum(r["observed"] == r["predicted"] for r in pairs),
        n_pairs=len(pairs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "freeze", "measure", "score"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    persist(
        a.out,
        {"build": build, "freeze": freeze, "measure": measure, "score": score}[
            a.action
        ](),
    )
