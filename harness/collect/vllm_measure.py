"""Measure the selected vLLM implementation with prepared GPU state."""

from contextlib import nullcontext
from unittest.mock import patch
import argparse
import json
import tempfile
from pathlib import Path
from statistics import median
import torch
from benchmarks.flashinfer.vllm_local import operator
from harness.native import sha
from harness.collect.paged_suite import time_graph


def native_inputs(folder, shape):
    b, h, g, q, p = shape

    def tensor(name):
        path = folder / (name + ".bin")
        return torch.from_file(
            str(path), size=path.stat().st_size // 2, dtype=torch.bfloat16
        ).cuda()

    keys = [tensor(x).view(b, p + q + 1, g, 128)[:, : p + q] for x in ("k", "v")]
    return (tensor("q").view(b * q, h, 128), *keys), {
        x: tensor(x).view(b * q, h, 128) for x in ("cutlass", "reference")
    }


def check(op, case, other):
    b, h, g, q, p = case["shape"]
    x, k, v = op["inputs"]
    strict = bool(other)
    rows = (
        list(range(b * q))
        if strict or b * q <= 8
        else sorted({i * q + j for i in (0, b // 2, b - 1) for j in (0, q // 2, q - 1)})
    )
    # A short two-token case can be checked exhaustively, across every request.
    if strict:
        query = x.float().view(b, g, h // g, 128)
        key = k.float().transpose(1, 2)
        val = v.float().transpose(1, 2)
        want = ((query @ key.transpose(-1, -2)) * 128**-0.5).softmax(-1) @ val
        want = want.view(b * q, h, 128)
    else:
        wants = []
        for idx in rows:
            end = p + idx % q + 1
            start = max(0, end - (case["window"] or end))
            key = k[idx // q, start:end].transpose(0, 1).float()
            val = v[idx // q, start:end].transpose(0, 1).float()
            query = x[idx].view(g, h // g, 128).float()
            wants.append(
                (((query @ key.transpose(-1, -2)) * 128**-0.5).softmax(-1) @ val).view(
                    h, 128
                )
            )
        want = torch.stack(wants)
    res = {}
    for name, y in dict(vllm=op["output"], **other).items():
        actual = y[rows].float()
        diff = (actual - want).abs()
        pos = int(diff.argmax())
        loc = [rows[pos // (h * 128)], (pos // 128) % h, pos % 128]
        maxerr = float(diff.max())
        avg = float(diff.mean())
        ok = (
            maxerr < 0.01 and avg < 0.001
            if strict
            else torch.allclose(actual, want, rtol=0.02, atol=0.013)
        )
        res[name] = dict(
            max_abs=maxerr if torch.isfinite(diff).all() else None,
            mean_abs=avg if torch.isfinite(diff).all() else None,
            nonfinite=int((~torch.isfinite(diff)).sum()),
            worst_token_head_col=loc,
            passed=ok,
        )
    if strict:
        diff = (other["cutlass"].float() - other["reference"].float()).abs()
        res["native_vs_native_reference"] = dict(
            max_abs=float(diff.max()), mean_abs=float(diff.mean())
        )
    return dict(
        checked_tokens=len(rows),
        criterion="max<0.01 and mean<0.001"
        if strict
        else "allclose atol=.013 rtol=.02",
        outputs=res,
    )


def launches(fn, tmp):
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    trace = Path(tmp) / "trace.json"
    prof.export_chrome_trace(str(trace))
    return [
        dict(
            symbol=e["name"],
            grid=e["args"].get("grid"),
            block=e["args"].get("block"),
            smem=e["args"].get("shared memory"),
        )
        for e in json.loads(trace.read_text())["traceEvents"]
        if e.get("cat") == "kernel"
    ]


def observe(case, folder, native):
    torch.manual_seed(67)
    extra = {}
    inp = None
    if case["shape"] in ([1, 20, 4, 1, 1], [2048, 1, 1, 1, 1]):
        inp, extra = native_inputs(native / str(case["shape"][0]), case["shape"])
    with operator(case, folder, inp) as op:
        op["combined"]()
        correctness = check(op, case, extra)
        m = op["metadata"]
        part = getattr(m, "decode", None) or getattr(m, "prefill", None)
        variant = type(part).__name__ if part is not None else type(m).__name__
        kernel = getattr(part, "kernel", None)
        if kernel is not None:
            variant += "." + kernel.value
        evidence = dict(
            case,
            backend=op["backend"],
            variant=variant,
            layout=op["layout"],
            correctness=correctness,
            fused_update=op["fused"],
        )
        for label in ("core", "combined"):
            if op["fused"] and label == "core":
                continue
            samples = time_graph(op[label])
            evidence[label] = dict(
                us=median(samples),
                samples_us=samples,
                launches=launches(op[label], folder),
            )
        return evidence


def run(args):
    suite = json.loads(args.suite.read_text())
    identity = dict(
        suite_sha256=sha(args.suite),
        partition=args.partition,
        device=str(torch.cuda.get_device_properties(0)),
        torch=str(torch.__version__),
    )
    import vllm, flashinfer

    identity.update(vllm=vllm.__version__, flashinfer=flashinfer.__version__)
    if args.partition == "holdout":
        if args.frozen is None:
            raise ValueError("freeze predictions before opening holdout")
        frozen = json.loads(args.frozen.read_text())
        if frozen["suite_sha256"] != identity["suite_sha256"] or [
            r["id"] for r in frozen["rows"]
        ] != [r["id"] for r in suite["holdout"]]:
            raise ValueError("incorrect holdout lock")
        identity["frozen_sha256"] = sha(args.frozen)
        if args.baseline:
            baseline = json.loads(args.baseline.read_text())
            if baseline["suite_sha256"] != identity["suite_sha256"] or [
                r["id"] for r in baseline["rows"]
            ] != [r["id"] for r in frozen["rows"]]:
                raise ValueError("incorrect baseline lock")
            identity["baseline_sha256"] = sha(args.baseline)
    obj = (
        json.loads(args.out.read_text())
        if args.out.exists()
        else dict(**identity, rows=[])
    )
    if any(obj.get(k) != v for k, v in identity.items()):
        raise ValueError("incompatible measurement resume")
    done = {r["id"] for r in obj["rows"] if r.get("error") is None}
    with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
        for case in suite[args.partition]:
            if case["id"] in done:
                continue
            try:
                budget = case.get("budget")
                with (
                    patch("flashinfer.decode.get_device_sm_count", return_value=budget)
                    if budget is not None
                    else nullcontext()
                ):
                    r = observe(case, folder, args.native)
            except (
                RuntimeError,
                ValueError,
                AssertionError,
                NotImplementedError,
                AttributeError,
            ) as e:
                import traceback

                r = dict(case, error=repr(e), traceback=traceback.format_exc())
            obj["rows"] = [x for x in obj["rows"] if x["id"] != case["id"]] + [r]
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.out)
            print(case["id"], r.get("error", r.get("variant")), flush=True)
            if args.fail_fast and "error" in r:
                raise RuntimeError(r["traceback"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--suite", type=Path, default=Path("configs/suites/vllm_b200.json"))
    a.add_argument("--partition", choices=["diagnostic", "holdout"], required=True)
    a.add_argument("--frozen", type=Path)
    a.add_argument("--baseline", type=Path)
    a.add_argument("--native", type=Path, default=Path("/tmp/attn-short-native"))
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--fail-fast", action="store_true")
    run(a.parse_args())
