#!/usr/bin/env bash
# Usage: bash build.sh FLASHMLA_SOURCE CUTLASS_SOURCE OUTPUT_SO
set -eu
src=$1
cutlass=$2
out=$3
here=$(cd "$(dirname "$0")" && pwd)
nvcc -std=c++20 -gencode arch=compute_100a,code=sm_100a -O3 -lineinfo --expt-relaxed-constexpr --shared -Xcompiler=-fPIC \
    -I"$src/csrc" -I"$src/csrc/kerutils/include" -I"$cutlass/include" \
    "$here/pipeline.cu" -lcuda -o "$out"
