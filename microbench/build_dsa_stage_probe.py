"""Compile clean and instrumented versions of the pinned SM100 FlashMLA kernel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

from harness.native import sha

HEAD = Path("kernels/sm100/prefill/sparse/fwd/head128")
SOURCE_DIGEST = "c1c6e688b24a538f6a4db390f5966357c700f45ae77bfb52fdf12c5ed35d15a2"
PARAM_DIGEST = "86fd6a8fc84b745e009c4e47651930e5a1a1051c120e37a7bb552ec445da4b9b"

HELPERS = r'''
#if DSA_STAGE_TRACE
namespace dsa_stage {
constexpr int header = 4;
constexpr int fields = 6;
constexpr int slots = header + 16*fields;
__device__ __forceinline__ unsigned long long now() {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
}
__device__ __forceinline__ bool sampled(const SparseAttnFwdParams& p, int row) {
    return p.stage_records && (row == p.stage_rows[0] || row == p.stage_rows[1] || row == p.stage_rows[2]);
}
__device__ __forceinline__ void put(const SparseAttnFwdParams& p, int slot, unsigned long long start) {
    const auto stop = now();
    auto* dst = p.stage_records + (static_cast<size_t>(blockIdx.x)*slots + slot)*2;
    dst[0] = start;
    dst[1] = stop;
}
}
#define DSA_WAIT_ON(enabled, slot, wait) do { \
    if (enabled) { const auto start = dsa_stage::now(); wait; dsa_stage::put(params, slot, start); } \
    else { wait; } \
} while (0)
#else
#define DSA_WAIT_ON(enabled, slot, wait) do { wait; } while (0)
#endif
'''


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"expected one FlashMLA source anchor: {before}")
    return text.replace(before, after)


def overlay(flash, output):
    source = flash / "csrc" / HEAD / "phase1.cuh"
    params = flash / "csrc/kernels/params.h"
    if (sha(source), sha(params)) != (SOURCE_DIGEST, PARAM_DIGEST):
        raise ValueError("FlashMLA source differs from the pinned BF16 cluster recipe")
    header = replace_once(params.read_text(), "struct SparseAttnFwdParams {", """struct SparseAttnFwdParams {
#if DSA_STAGE_TRACE
    unsigned long long* stage_records;
    int stage_rows[3];
#endif""")
    param_copy = output / "kernels/params.h"
    param_copy.parent.mkdir(parents=True, exist_ok=True)
    param_copy.write_text(header)
    body = replace_once(source.read_text(), "using namespace cute;", "using namespace cute;\n" + HELPERS)
    body = replace_once(body, "    const int lane_idx = threadIdx.x % 32;", """    const int lane_idx = threadIdx.x % 32;
#if DSA_STAGE_TRACE
    const bool row_marker = params.stage_records && threadIdx.x == 0;
    const bool sample_row = dsa_stage::sampled(params, s_q_idx);
    if (row_marker) dsa_stage::put(params, 0, dsa_stage::now());
#endif""")
    body = replace_once(body, "        // Wait for the last GEMM\n        plan.bar_sv_done[(num_k_blocks-1)%NUM_BUFS].wait(((num_k_blocks-1)/NUM_BUFS)&1);", """        // Wait for the last GEMM
        DSA_WAIT_ON(row_marker && sample_row, 1, plan.bar_sv_done[(num_k_blocks-1)%NUM_BUFS].wait(((num_k_blocks-1)/NUM_BUFS)&1));""")
    body = replace_once(body, "            cute::TMEM::Allocator2Sm().free(0, 512);", """            cute::TMEM::Allocator2Sm().free(0, 512);
#if DSA_STAGE_TRACE
            if (row_marker) dsa_stage::put(params, 2, dsa_stage::now());
#endif""")
    body = replace_once(body, "            // S -> T copy for Q", """#if DSA_STAGE_TRACE
            if (sample_row) dsa_stage::put(params, 3, dsa_stage::now());
#endif
            // S -> T copy for Q""")
    waits = (
        ("plan.bar_k_part0_ready[cur_buf].wait((k/NUM_BUFS)&1);", "k", 0),
        ("plan.bar_p_free[(k-1)%NUM_BUFS].wait(((k-1)/NUM_BUFS)&1);", "k", 1),
        ("plan.bar_k_part1_ready[cur_buf].wait((k/NUM_BUFS)&1);", "k", 2),
        ("plan.bar_so_ready[cur_buf].wait(((k-1)/NUM_BUFS)&1);", "(k-1)", 3),
        ("plan.bar_v_part0_ready[cur_buf].wait(((k-1)/NUM_BUFS)&1);", "(k-1)", 4),
        ("plan.bar_v_part1_ready[cur_buf].wait(((k-1)/NUM_BUFS)&1);", "(k-1)", 5),
    )
    for statement, tile, field in waits:
        body = replace_once(body, statement, f"DSA_WAIT_ON(sample_row, 4+6*{tile}+{field}, {statement[:-1]});")
    (output / "phase1_trace.cuh").write_text(body)


def build(flash, cutlass, output, nvcc):
    output.mkdir(parents=True, exist_ok=True)
    overlay(flash, output)
    src = Path(__file__).parent / "cuda/dsa/stage_probe.cu"

    def compile_variant(variant, trace):
        binary = output / f"{variant}.so"
        cmd = [nvcc, "-std=c++20", "-gencode", "arch=compute_100a,code=sm_100a", "-O3", "-lineinfo",
               "--expt-relaxed-constexpr", "--shared", "-Xcompiler=-fPIC", "-Xptxas=-v", f"-DDSA_STAGE_TRACE={trace}",
               *(f"-I{x}" for x in (output, flash/"csrc"/HEAD, flash/"csrc", flash/"csrc/kerutils/include", cutlass/"include")),
               str(src), "-lcuda", "-o", str(binary)]
        with (output / f"{variant}.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        return binary

    with ThreadPoolExecutor(2) as pool:
        for future in (pool.submit(compile_variant, "clean", 0), pool.submit(compile_variant, "trace", 1)):
            print(future.result(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("flash", "cutlass", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--nvcc", default="/usr/local/cuda/bin/nvcc")
    args = p.parse_args()
    build(args.flash.resolve(), args.cutlass.resolve(), args.output.resolve(), args.nvcc)
