// Independent transport-only rings. No consumer ALU loop sets the memory rate.
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr) do { auto rc = (expr); if (rc != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(rc)); std::exit(2); \
} } while (0)

constexpr int rounds = 64;

__device__ inline unsigned smem_address(void* ptr) {
  return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

template<int Packet, int Slots>
__global__ void async_ring(const unsigned* src, unsigned* sink, int panels, int origin) {
  extern __shared__ __align__(128) unsigned char shared[];
  auto issue = [&](int j) {
    unsigned panel = (origin + j * gridDim.x + blockIdx.x) % panels;
    auto stage = shared + j % Slots * Packet;
    auto input = src + size_t(panel) * (Packet / 4);
    for (int i = threadIdx.x; i < Packet / 16; i += blockDim.x) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
          "r"(smem_address(stage + i * 16)), "l"(input + i * 4) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  for (int j = 0; j < Slots; ++j) issue(j);
  for (int j = Slots; j < rounds; ++j) {
    asm volatile("cp.async.wait_group %0;" :: "n"(Slots - 1) : "memory");
    issue(j);
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  if (!threadIdx.x) sink[blockIdx.x] =
      *reinterpret_cast<unsigned*>(shared + (rounds - 1) % Slots * Packet);
}

template<int Packet, int Slots>
__global__ void tma_ring(const __grid_constant__ CUtensorMap map,
                        unsigned* sink, int panels, int origin) {
  extern __shared__ __align__(128) unsigned char shared[];
  auto barriers = reinterpret_cast<unsigned long long*>(shared + Slots * Packet);
  if (threadIdx.x) return;
  for (int i = 0; i < Slots; ++i)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::
        "r"(smem_address(barriers + i)) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  auto issue = [&](int j) {
    int slot = j % Slots;
    unsigned panel = (origin + j * gridDim.x + blockIdx.x) % panels;
    unsigned barrier = smem_address(barriers + slot);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
        "r"(barrier), "r"(Packet) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2,%3}], [%4];" :: "r"(smem_address(shared + slot * Packet)),
        "l"(&map), "r"(0), "r"(panel * Packet / 256), "r"(barrier) : "memory");
  };
  for (int j = 0; j < Slots; ++j) issue(j);
  for (int j = 0; j < rounds; ++j) {
    unsigned barrier = smem_address(barriers + j % Slots);
    asm volatile("{ .reg .pred done; WAIT: mbarrier.try_wait.parity.shared::cta.b64"
        " done, [%0], %1; @!done bra WAIT; }" :: "r"(barrier), "r"((j / Slots) & 1) : "memory");
    if (j + Slots < rounds) issue(j + Slots);
  }
  sink[blockIdx.x] = *reinterpret_cast<unsigned*>(shared + (rounds - 1) % Slots * Packet);
}

__global__ void initialize(unsigned* ptr, size_t words) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
       i += size_t(blockDim.x) * gridDim.x)
    ptr[i] = (unsigned(i) * 0x9e3779b9u) ^ 0x5aa55aa5u;
}

template<int Packet, int Slots, bool Tma>
void sweep(unsigned* src, unsigned* sink, int sms, int l2, bool holdout, bool neighborhood) {
  constexpr int transfers = 16;
  constexpr int shared = Slots * Packet + (Tma ? 8 * Slots : 0);
  auto* kernel = Tma ? reinterpret_cast<const void*>(tma_ring<Packet, Slots>)
                     : reinterpret_cast<const void*>(async_ring<Packet, Slots>);
  CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
  auto grid = holdout ? std::vector<int>{4, 16, 64} : std::vector<int>{1, 8, 32, sms};
  if (neighborhood) grid = {48, 56, 72, 80, 96, 112};
  for (int blocks : grid) {
    for (int streaming : {0, 1}) {
      // Hot working set is intentionally below the measured L2 capacity.
      // Cold mode rotates origins between individual launches in a 512 MiB ring.
      int panels = (streaming ? 512 * 1024 * 1024 : l2 / 8) / Packet;
      CUtensorMap map{};
      if constexpr (Tma) {
        uint64_t dims[] = {128, uint64_t(panels) * Packet / 256};
        uint64_t stride[] = {256};
        uint32_t box[] = {128, Packet / 256}, unit[] = {1, 1};
        if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, src, dims,
             stride, box, unit, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
             CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
          std::exit(3);
      }
      auto launch = [&](int index) {
        int origin = streaming ? int((size_t(index) * blocks * rounds) % panels) : 0;
        if constexpr (Tma) tma_ring<Packet, Slots><<<blocks, 32, shared>>>(map, sink, panels, origin);
        else async_ring<Packet, Slots><<<blocks, 128, shared>>>(src, sink, panels, origin);
        return origin;
      };
      cudaEvent_t start, end;
      CHECK(cudaEventCreate(&start));
      CHECK(cudaEventCreate(&end));
      for (int window = -2; window < 7; ++window) {
        CHECK(cudaEventRecord(start));
        int origin = 0;
        for (int i = 0; i < transfers; ++i) origin = launch((window + 2) * transfers + i);
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, end));
        unsigned actual;
        CHECK(cudaMemcpy(&actual, sink, sizeof(actual), cudaMemcpyDeviceToHost));
        int last = (origin + (rounds - 1) * blocks) % panels;
        unsigned expected = (unsigned(last) * (Packet / 4) * 0x9e3779b9u) ^ 0x5aa55aa5u;
        if (actual != expected) std::exit(4);
        if (window >= 0)
          std::printf("%s,%d,%d,%d,%d,%d,%.9g\n", Tma ? "tma" : "cp_async",
                      blocks, Packet, Slots, streaming, window,
                      double(blocks) * rounds * Packet * transfers / (ms * 1000));
      }
      CHECK(cudaEventDestroy(start));
      CHECK(cudaEventDestroy(end));
    }
  }
}

int main(int argc, char** argv) {
  bool latency = false, holdout = false, neighborhood = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--latency") == 0) latency = true;
    else if (std::strcmp(argv[i], "--holdout") == 0) holdout = true;
    else if (std::strcmp(argv[i], "--neighborhood") == 0) neighborhood = true;
    else return 1;
  }
  cudaDeviceProp device;
  CHECK(cudaGetDeviceProperties(&device, 0));
  constexpr size_t bytes = 512ull << 20;
  unsigned *src, *sink;
  CHECK(cudaMalloc(&src, bytes));
  CHECK(cudaMalloc(&sink, device.multiProcessorCount * sizeof(unsigned)));
  initialize<<<512, 256>>>(src, bytes / 4);
  CHECK(cudaDeviceSynchronize());
  std::puts("transport,blocks,packet_bytes,outstanding,streaming,window,bytes_per_us");
  if (latency) {
    sweep<32768, 1, true>(src, sink, device.multiProcessorCount, device.l2CacheSize, holdout, neighborhood);
    sweep<16384, 1, false>(src, sink, device.multiProcessorCount, device.l2CacheSize, holdout, neighborhood);
  } else {
    sweep<32768, 3, true>(src, sink, device.multiProcessorCount, device.l2CacheSize, holdout, neighborhood);
    sweep<16384, 8, false>(src, sink, device.multiProcessorCount, device.l2CacheSize, holdout, neighborhood);
  }
  CHECK(cudaFree(src));
  CHECK(cudaFree(sink));
}
