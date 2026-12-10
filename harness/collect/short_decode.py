"""Export the exact BF16 operands/results of the two rejected CUTLASS cases."""

import os
import subprocess
from pathlib import Path
from harness.native import arguments


def export(build, cutlass, out):
    gen = Path(build) / "generated/decode"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    src = (gen / "driver.cu").read_text()
    anchor = "    const double kMaxDiffThresh"
    assert src.count(anchor) == 1
    dump = r"""
    auto dump = [&](const char* name, auto& data) {
      std::vector<Element> host(data.size());
      if (cudaMemcpy(host.data(),data.get(),data.size()*sizeof(Element),cudaMemcpyDeviceToHost)!=cudaSuccess) std::exit(3);
      auto file=std::string(std::getenv("ATTENTION_EXPORT"))+"/"+name+".bin";
      std::ofstream stream(file, std::ios::binary);
      stream.write(reinterpret_cast<const char*>(host.data()),host.size()*sizeof(Element));
      if(!stream) std::exit(4);
    };
    dump("q",block_q); dump("k",block_cache_k); dump("v",block_cache_v);
    dump("cutlass",block_o); dump("reference",block_ref_o);
"""
    source = out / "driver.cu"
    source.write_text("#include <fstream>\n" + src.replace(anchor, dump + anchor))
    binary = out / "decode"
    src_root = Path(cutlass)
    subprocess.run(
        [
            "/usr/local/cuda/bin/nvcc",
            "-arch=sm_100a",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-O3",
            "-std=c++17",
            "-I" + str(gen),
            "-I" + str(src_root / "examples/77_blackwell_fmha"),
            "-I" + str(src_root / "include"),
            "-I" + str(src_root / "tools/util/include"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    for shape in ([1, 20, 4, 1, 1], [2048, 1, 1, 1, 1]):
        dest = out / str(shape[0])
        dest.mkdir(exist_ok=True)
        result = subprocess.run(
            [str(binary), *arguments(binary, shape, True)],
            env=dict(os.environ, ATTENTION_EXPORT=str(dest)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
        (dest / "check.log").write_text(result.stdout)
        if not (dest / "reference.bin").is_file():
            raise RuntimeError(result.stdout)


if __name__ == "__main__":
    import sys

    export(*sys.argv[1:])
