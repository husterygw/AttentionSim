#include <initializer_list>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>

namespace cg = cooperative_groups;
static void check(cudaError_t error) {
  if (error != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
    std::exit(1);
  }
}

// Each CTA publishes a partial value and its local log-sum-exp state in DSM.
__global__ void cluster_merge(const float *in, float *out) {
  extern __shared__ float partial[];
  auto cluster = cg::this_cluster();
  unsigned lane = threadIdx.x;
  if (lane < 130) partial[lane] = in[blockIdx.x * 130 + lane];
  cluster.sync();
  if (cluster.block_rank() == 0 && lane < 128) {
    float sum = 0, total = 0, peak = -INFINITY;
    for (unsigned i = 0; i < cluster.num_blocks(); ++i) {
      float *other = cluster.map_shared_rank(partial, i);
      float high = fmaxf(peak, other[0]);
      float a = expf(peak-high), b = expf(other[0]-high);
      sum = sum*a + other[lane+2]*b;
      total = total*a + other[1]*b;
      peak = high;
    }
    out[blockIdx.x / cluster.num_blocks()*128 + lane] = sum/total;
  }
  cluster.sync();
}

int main() {
  float *in, *out;
  constexpr unsigned max_rows = 128, max_splits = 16;
  constexpr unsigned bytes = 174872; // Q8 CGA decode dynamic SMEM
  check(cudaMallocManaged(&in, max_rows * max_splits * 130 * sizeof(float)));
  check(cudaMallocManaged(&out, max_rows * 128 * sizeof(float)));
  for (unsigned i=0;i<max_rows*max_splits*130;++i) in[i]=1;
  check(cudaFuncSetAttribute(cluster_merge,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
  check(cudaFuncSetAttribute(cluster_merge,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
  std::puts("rows,splits,capacity_clusters,repeat,us");
  for (unsigned rows: {1u,8u,16u,32u,64u,128u}) {
    for (unsigned splits=1;splits<=max_splits;++splits) {
      cudaLaunchConfig_t cfg{};
      cfg.blockDim=dim3(512);cfg.gridDim=dim3(rows*splits);cfg.dynamicSmemBytes=bytes;
      cudaLaunchAttribute attrs[2]{};
      attrs[0].id=cudaLaunchAttributeClusterDimension;
      attrs[0].val.clusterDim={splits,1,1};
      attrs[1].id=cudaLaunchAttributeClusterSchedulingPolicyPreference;
      attrs[1].val.clusterSchedulingPolicyPreference=cudaClusterSchedulingPolicySpread;
      cfg.attrs=attrs;cfg.numAttrs=2;
      int capacity;
      check(cudaOccupancyMaxActiveClusters(&capacity,cluster_merge,&cfg));
      if (!capacity) continue;
      cudaStream_t stream;
      check(cudaStreamCreate(&stream));cfg.stream=stream;
      check(cudaLaunchKernelEx(&cfg,cluster_merge,in,out));
      check(cudaStreamSynchronize(stream));
      if (out[(rows-1)*128] != 1) return 2;
      cudaGraph_t graph; cudaGraphExec_t exec;
      check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
      for (int i=0;i<30;++i) check(cudaLaunchKernelEx(&cfg,cluster_merge,in,out));
      check(cudaStreamEndCapture(stream,&graph)); check(cudaGraphInstantiate(&exec,graph,0));
      for (int i=0;i<5;++i) check(cudaGraphLaunch(exec,stream));
      cudaEvent_t a,b; check(cudaEventCreate(&a));check(cudaEventCreate(&b));
      for (int r=0;r<7;++r) {
        check(cudaEventRecord(a,stream));check(cudaGraphLaunch(exec,stream));check(cudaEventRecord(b,stream));
        check(cudaEventSynchronize(b));float ms;check(cudaEventElapsedTime(&ms,a,b));
        std::printf("%u,%u,%d,%d,%.9g\n",rows,splits,capacity,r,ms*1000/30);
      }
      check(cudaEventDestroy(a));check(cudaEventDestroy(b));check(cudaGraphExecDestroy(exec));
      check(cudaGraphDestroy(graph));check(cudaStreamDestroy(stream));
    }
  }
  check(cudaFree(in));check(cudaFree(out));
}
