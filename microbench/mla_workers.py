"""Fixed no-split cubin workgroups on synthetic paged inputs; no vLLM timing or selector."""

import argparse
import ctypes as C
from pathlib import Path
import subprocess
import tempfile
from statistics import median

import torch
from benchmarks.flashinfer.mla import samples
from harness.native import persist, sha

HERE = Path(__file__).resolve().parent
REV = "2d6a5a029eefcc388ec0ceb87efb55d8bcce5c3c"


def compile_shim(data, cache, build, cuda, fp8=False):
    meta = cache / "include/flashInferMetaInfo.h"
    # Restrict the metadata translation unit to the selected worker ABIs in this experiment.
    lines = meta.read_text().splitlines(True)
    (build / "flashInferMetaInfo.h").write_text(
        "".join(
            l
            for l in lines
            if not l.startswith("{ DATA_TYPE")
            or all(
                t in l
                for t in (
                    ("QkvE4m3" if fp8 else "QkvBfloat16") + "OBfloat16HQk576HV512",
                    "PagedKvDenseP64",
                    "Persistent",
                )
            )
        )
    )
    lib = build / "worker.so"
    subprocess.run(
        [
            str(cuda / "bin/nvcc"),
            "-shared",
            "-Xcompiler=-fPIC",
            "-std=c++17",
            "-arch=sm_100a",
            "--expt-relaxed-constexpr",
            f"-I{build}",
            f"-I{data}/include",
            f"-I{data}/cutlass/include",
            f"-I{data}/cccl/libcudacxx/include",
            f"-L{cuda}/lib64/stubs",
            str(HERE / "cuda/mla/fixed_worker.cu"),
            "-lcuda",
            "-o",
            str(lib),
        ],
        check=True,
    )
    return lib


def bindings(path):
    lib = C.CDLL(str(path))
    lib.worker_error.restype = C.c_char_p
    lib.worker_open.argtypes = [C.c_char_p, C.c_char_p]
    lib.worker_open.restype = C.c_void_p
    lib.worker_launch.argtypes = [C.c_void_p] + [C.c_int] * 5 + [C.c_void_p] * 6
    lib.worker_close.argtypes = [C.c_void_p]
    return lib


def probe(
    lib,
    worker,
    heads,
    qtile,
    width,
    peers,
    depth,
    clusters,
    private,
    tail=None,
    fp8=False,
):
    # One cluster covers all heads in the two-CTA case. Other probes use one Q group.
    step = 128 if qtile == 64 else 256
    k = (depth - 1) * step + (tail or step)
    b = clusters
    npages = (k + 63) // 64
    stride = npages + npages % 2
    groups_v = 1 if peers == 2 else 512 // width
    pages = b * npages if private else npages
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(b, heads, 576, **opts)
    c = torch.randn(pages, 64, 576, **opts)
    if fp8:
        q, c = q.to(torch.float8_e4m3fn), c.to(torch.float8_e4m3fn)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(-1, npages)
    if not private:
        table = table.expand(b, -1)
    table = torch.nn.functional.pad(table, (0, stride - npages)).contiguous()
    lens = torch.full((b,), k, device="cuda", dtype=torch.int32)
    out = torch.full((b, heads, 512), float("nan"), **opts)

    def run():
        rc = lib.worker_launch(
            worker,
            b,
            heads,
            k,
            pages,
            stride,
            q.data_ptr(),
            c.data_ptr(),
            table.data_ptr(),
            lens.data_ptr(),
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(lib.worker_error().decode())

    run()
    # Validate all V slices including the last head of a two-CTA pair.
    i = b - 1
    pages_ref = c.view(torch.uint8)[table[i, :npages].long()].view(c.dtype)
    kv = pages_ref.flatten(0, 1)[:k].float()
    ref = (q[i, -1].float() @ kv.T * 192**-0.5).softmax(0) @ kv[:, :512]
    torch.testing.assert_close(
        out[i, -1].float(),
        ref,
        atol=0.045 if fp8 else 0.013,
        rtol=0.06 if fp8 else 0.03,
    )
    return dict(
        depth=depth,
        tokens=k,
        workers=b * groups_v * peers,
        groups=b,
        placement="private" if private else "shared",
        unique_bytes=pages * 64 * 576 * c.element_size(),
        samples_us=samples(run),
    )


def collect(out, cache, cuda, prebuilt=None, fp8=False):
    from importlib.util import find_spec

    props = torch.cuda.get_device_properties(0)
    if "B200" not in props.name or props.multi_processor_count != 148:
        raise ValueError("requires B200 148 SM")
    data = Path(find_spec("flashinfer").origin).parent / "data"
    torch.manual_seed(85941)
    torch.empty(1, device="cuda")  # Activate the primary context before cuModuleLoad.
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        lib = bindings(prebuilt or compile_shim(data, cache, Path(tmp), cuda, fp8))
        checksums = {
            n: v
            for v, n in (
                l.split() for l in (cache / "checksums.txt").read_text().splitlines()
            )
        }
        for qt, peers in ((8, 1), (16, 1), (64, 1), (64, 2)):
            for width in (256,) if peers == 2 else (128, 256, 512):
                step = 128 if qt == 64 else 256
                hv = f"HVPerCta{width}" if width < 512 else ""
                suffix = ("2Cta" if peers == 2 else "") + (
                    "KeepsAb" if qt == 64 else "SwapsAb"
                )
                precision = "E4m3" if fp8 else "Bfloat16"
                name = f"fmhaSm100fKernel_Qkv{precision}OBfloat16HQk576HV512{hv}PagedKvDenseP64VarSeqQ{qt}Kv{step}Persistent{suffix}ForGen"
                path = cache / (name + ".cubin")
                if not path.exists():
                    from flashinfer.jit.cubin_loader import get_artifact

                    artifact = get_artifact(
                        f"{REV}/fmha/trtllm-gen/{path.name}", checksums[path.name]
                    )
                    if not path.exists() and artifact:
                        # A custom cache may differ from FlashInfer's download directory.
                        path = Path(tmp) / path.name
                        path.write_bytes(artifact)
                if not path.is_file() or sha(path) != checksums[path.name]:
                    raise ValueError(f"wrong cubin {path.name}")
                sass = subprocess.check_output(
                    [str(cuda / "bin/cuobjdump"), "-sass", str(path)], text=True
                )
                mma = "UTCQMMA.2CTA" if fp8 else "UTCHMMA.2CTA"
                if peers == 2 and mma not in sass:
                    raise ValueError("missing two-CTA MMA instruction")
                w = lib.worker_open(str(path).encode(), name.encode())
                if not w:
                    raise RuntimeError(lib.worker_error().decode())
                unit = peers if peers == 2 else 512 // width
                hs = 128 if peers == 2 else qt
                obs = []
                for workers in (unit, 32, 148, 592):
                    groups = max(1, workers // unit)
                    for depth in (1, 2, 3, 4, 8, 16):
                        obs.append(
                            probe(
                                lib,
                                w,
                                hs,
                                qt,
                                width,
                                peers,
                                depth,
                                groups,
                                False,
                                fp8=fp8,
                            )
                        )
                    for depth in (4, 16):
                        obs.append(
                            probe(
                                lib,
                                w,
                                hs,
                                qt,
                                width,
                                peers,
                                depth,
                                groups,
                                True,
                                fp8=fp8,
                            )
                        )
                for tail in (1, step // 4, step // 2):
                    obs.append(
                        probe(lib, w, hs, qt, width, peers, 1, 1, False, tail, fp8=fp8)
                    )
                print(
                    qt,
                    width,
                    peers,
                    [round(median(r["samples_us"]), 2) for r in obs[:6]],
                    flush=True,
                )
                rows.append(
                    dict(
                        q_tile=qt,
                        v_width=width,
                        cta_group=peers,
                        symbol=name,
                        cubin_sha256=sha(path),
                        two_cta_mma=mma in sass,
                        observations=obs,
                    )
                )
                lib.worker_close(w)
    persist(
        out,
        dict(
            device=props.name,
            uuid=str(props.uuid),
            sm=props.multi_processor_count,
            torch=torch.__version__,
            input_dtype="fp8_e4m3" if fp8 else "bf16",
            metadata_sha256=sha(cache / "include/flashInferMetaInfo.h"),
            shim_sha256=sha(HERE / "cuda/mla/fixed_worker.cu"),
            rows=rows,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache/flashinfer/cubins" / REV / "fmha/trtllm-gen",
    )
    p.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda"))
    p.add_argument("--prebuilt", type=Path)
    p.add_argument("--fp8", action="store_true")
    a = p.parse_args()
    collect(a.out, a.cache, a.cuda, a.prebuilt, a.fp8)
