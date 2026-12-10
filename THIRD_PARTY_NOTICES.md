The optional fixed-schedule CUDA benchmarks instantiate NVIDIA CUTLASS example 77.
Supply a CUTLASS source checkout when building those benchmarks. The specializer
retains the upstream notices in all generated CUDA sources and headers. The
tested CUTLASS revision and source-tree diff digest are recorded in the device
inventory. The CPU simulator and its frozen calibration have no CUTLASS runtime
dependency. FlashInfer and Triton are optional GPU benchmark dependencies.

The optional SM100 DSA service probe adapts the head128 kernel and launch code
from vllm-project/FlashMLA commit 0eee43b12f034b657133cf2afca6a72ebb6efccf.
The FlashMLA MIT license is included alongside the adapted source in
`microbench/cuda/dsa/FlashMLA-LICENSE`. Its build uses the headers at that
commit and the corresponding NVIDIA CUTLASS submodule commit
147f5673d0c1c3dcf66f78d677fd647e4a020219.
