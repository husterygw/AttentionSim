"""Paired local vLLM timings. Identical BF16 operands and page IDs in each pair."""

import argparse
import json
import tempfile
from pathlib import Path
from statistics import median

import torch
from benchmarks.flashinfer.vllm_local import operator
from harness.native import sha
from harness.collect.vllm_measure import launches


def verify(op, case, fp8):
    b, h, g, q, p = case["shape"]
    x, k, v = op["inputs"]
    layer = op["layer"]
    scales = [float(getattr(layer, "_" + n + "_scale_float")) for n in ("q", "k", "v")]

    def operand(t, scale, quantized):
        if quantized:
            return (t.float() / scale).clamp(-448, 448).to(
                torch.float8_e4m3fn
            ).float() * scale
        return t.float()

    m = op["metadata"]
    qdtype = m.q_data_type_decode if q == 1 else m.q_data_type_prefill
    quant_q = qdtype == torch.float8_e4m3fn
    maxerr = 0.0
    sumsq = signal = 0.0
    ok = True
    cache_ok = True
    cache = op["cache"].view(torch.float8_e4m3fn) if fp8 else op["cache"]
    rows = sorted({(i, j) for i in (0, b // 2, b - 1) for j in (0, q // 2, q - 1)})
    for i, j in rows:
        end = p + j + 1
        lo = max(0, end - (case["window"] or end))
        key = operand(k[i, lo:end], scales[1], fp8).transpose(0, 1)
        val = operand(v[i, lo:end], scales[2], fp8).transpose(0, 1)
        query = operand(x[i * q + j], scales[0], quant_q).view(g, h // g, 128)
        ref = (((query @ key.transpose(-1, -2)) * 128**-0.5).softmax(-1) @ val).reshape(
            h, 128
        )
        y = op["output"][i * q + j].float()
        err = y - ref
        maxerr = max(maxerr, float(err.abs().max()))
        sumsq += float(err.square().sum())
        signal += float(ref.square().sum())
        page = op["table"][i, (end - 1) // 64].long()
        cached = cache[page, :, (end - 1) % 64].float()
        kk, vv = cached.chunk(2, -1)
        cache_ok &= torch.equal(kk * (scales[1] if fp8 else 1), key[:, -1])
        cache_ok &= torch.equal(vv * (scales[2] if fp8 else 1), val[:, -1])
        ok &= bool(torch.isfinite(y).all())
        if not fp8:
            ok &= torch.allclose(y, ref, atol=0.013, rtol=0.02)
    rel = (sumsq / max(signal, 1e-30)) ** 0.5
    return dict(
        passed=bool(ok and cache_ok and (not fp8 or rel <= 0.06)),
        cache_checked=cache_ok,
        relative_l2=rel,
        max_abs=maxerr,
        checked_query_rows=len(rows),
        scales=scales,
        input_q=str(x.dtype),
        fmha_q=str(qdtype),
        kv=str(cache.dtype),
        output=str(op["output"].dtype),
    )


def capture(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(30):
            fn()
    return graph


def pair(case, tmp, idx):
    kept = {}
    graphs = {}
    obs = {}
    for name in ("bf16", "fp8") if idx % 2 == 0 else ("fp8", "bf16"):
        torch.manual_seed(4321 + idx)
        with operator(
            dict(case, cache_dtype="fp8" if name == "fp8" else "auto"),
            tmp,
            inputs=next(iter(kept.values()))["inputs"] if kept else None,
        ) as op:
            if kept and not torch.equal(
                op["table"], next(iter(kept.values()))["table"]
            ):
                raise ValueError("page table mismatch")
            op["combined"]()
            check = verify(op, case, name == "fp8")
            meta = op["metadata"]
            part = meta.decode if case["phase"] == "generation" else meta.prefill
            obs[name] = dict(
                check=check,
                backend=op["backend"],
                variant=type(part).__name__,
                layout=op["layout"],
            )
            for label in ("core", "combined"):
                obs[name][label] = dict(
                    launches=launches(op[label], tmp), samples_us=[]
                )
                graphs[name, label] = capture(op[label])
            kept[name] = op
    for label in ("core", "combined"):
        for _ in range(5):
            for name in ("bf16", "fp8"):
                graphs[name, label].replay()
        for rep in range(7):
            for name in ("bf16", "fp8") if (idx + rep) % 2 == 0 else ("fp8", "bf16"):
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                graphs[name, label].replay()
                b.record()
                b.synchronize()
                obs[name][label]["samples_us"].append(a.elapsed_time(b) * 1000 / 30)
        for name in obs:
            obs[name][label]["us"] = median(obs[name][label]["samples_us"])
    return dict(**case, measurements=obs)


def run(suite, part, out, lock):
    import vllm, flashinfer

    cases = json.loads(suite.read_text())[part]
    meta = dict(
        suite_sha256=sha(suite),
        partition=part,
        device=str(torch.cuda.get_device_properties(0)),
        torch=str(torch.__version__),
        vllm=vllm.__version__,
        flashinfer=flashinfer.__version__,
        runner=sha(__file__),
        operator=sha(Path(__file__).resolve().parents[2] / "benchmarks/flashinfer/vllm_local.py"),
    )
    if part == "holdout":
        if not lock:
            raise ValueError("missing prediction lock")
        frozen = json.loads(lock.read_text())
        if frozen["suite_sha256"] != meta["suite_sha256"] or [
            r["id"] for r in frozen["rows"]
        ] != [r["id"] for r in cases]:
            raise ValueError("wrong holdout prediction lock")
        meta["frozen_sha256"] = sha(lock)
    obj = json.loads(out.read_text()) if out.exists() else dict(**meta, rows=[])
    if any(obj.get(k) != v for k, v in meta.items()):
        raise ValueError("incompatible capture")
    done = {r["id"] for r in obj["rows"]}
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        for idx, c in enumerate(cases):
            if c["id"] in done:
                continue
            r = pair(c, tmp, idx)
            obj["rows"].append(r)
            tmpfile = out.with_suffix(".tmp")
            tmpfile.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
            tmpfile.replace(out)
            print(
                c["id"],
                [v["check"]["passed"] for v in r["measurements"].values()],
                flush=True,
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("suite", type=Path)
    a.add_argument("partition", choices=["diagnostic", "holdout"])
    a.add_argument("out", type=Path)
    a.add_argument("--lock", type=Path)
    v = a.parse_args()
    run(v.suite, v.partition, v.out, v.lock)
