#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cstdlib>
#include <iostream>

namespace attention_probe {
enum Stage { Qk, Pv, Barrier, CopyIssue, KvWait, ScoreRead, OnlineToP, FinalStats, Count };
struct Counter { unsigned long long ns, samples; };
__device__ Counter counters[Count];

__device__ inline bool selected() {
  return blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0;
}

__device__ inline unsigned long long timestamp() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

__device__ inline void record(Stage stage, unsigned long long start) {
  auto elapsed = timestamp() - start;
  atomicAdd(&counters[stage].ns, elapsed);
  atomicAdd(&counters[stage].samples, 1ull);
}

template<class Op>
__device__ inline void mma(Stage stage, Op op) {
  if (!selected()) {
    op();
    return;
  }
  // Keep the subsequent dynamic CUTLASS storage aligned for swizzled TMA.
  __shared__ alignas(1024) uint64_t barrier_storage[128];
  auto& barrier = barrier_storage[127];
  auto prepare = [&] {
    if (cute::elect_one_sync()) cute::initialize_barrier(barrier, 1);
    cutlass::arch::fence_barrier_init();
    __syncwarp();
  };
  prepare();
  auto empty = timestamp();
  cutlass::arch::umma_arrive(&barrier);
  cute::wait_barrier(barrier, 0);
  if ((threadIdx.x & 31) == 0) record(Barrier, empty);
  prepare();
  auto start = timestamp();
  op();
  cutlass::arch::umma_arrive(&barrier);
  cute::wait_barrier(barrier, 0);
  if ((threadIdx.x & 31) == 0) record(stage, start);
}

inline void reset() {
  Counter zeros[Count] = {};
  if (cudaMemcpyToSymbol(counters, zeros, sizeof(zeros)) != cudaSuccess) std::exit(5);
}

inline void print() {
  Counter values[Count];
  if (cudaMemcpyFromSymbol(values, counters, sizeof(values)) != cudaSuccess) std::exit(5);
  char const* names[] = {"qk", "pv", "barrier", "copy_issue", "kv_wait",
                        "score_read", "online_to_p", "final_stats"};
  for (int i = 0; i < Count; ++i)
    if (values[i].samples)
      std::cout << "phase_ns " << names[i] << ' ' << values[i].ns << ' '
                << values[i].samples << '\n';
}
}
