#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace cg = cooperative_groups;
static void check(cudaError_t err) {
  if (err != cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(err)); std::exit(1); }
}

// One cluster per KV group. R heads each have one (max, sum, unnormalized O)
// per rank. Stripe output elements across ranks in both measurements.
template<bool Merge>
__global__ void grouped(const float *input, float *out, int rows) {
  extern __shared__ float shared[];
  auto cluster = cg::this_cluster();
  int rank = cluster.block_rank(), splits = cluster.num_blocks();
  int group = blockIdx.x / splits;
  const float *src = input + size_t(blockIdx.x) * rows * 130;
  for (int i=threadIdx.x; i<rows*130; i+=blockDim.x)
    static_cast<volatile float*>(shared)[i] = src[i];
  if constexpr (Merge) cluster.sync();
  else __syncthreads();
  for (int j=rank*32+(threadIdx.x/32)*32*splits+threadIdx.x%32; j<rows*128;
       j+=blockDim.x*splits) {
    int offset=(j/128)*130, col=j%128;
    float sum=0.f, norm=0.f, peak=-INFINITY;
    if constexpr (Merge) {
      for (int s=0; s<splits; ++s) {
        float *p=cluster.map_shared_rank(shared,s)+offset;
        float high=fmaxf(peak,p[0]);
        float a=expf(peak-high), b=expf(p[0]-high);
        sum=sum*a+p[2+col]*b; norm=norm*a+p[1]*b; peak=high;
      }
    } else {
      sum=shared[offset+2+col]; norm=shared[offset+1];
    }
    out[group*rows*128+j]=sum/norm;
  }
  if constexpr (Merge) cluster.sync();
}

int main() {
  constexpr int max_blocks=160, max_heads=32;
  std::mt19937 rng(4037);
  std::uniform_real_distribution<float> random(-1.f,1.f);
  std::vector<float> host(max_blocks*max_heads*130);
  for (size_t i=0; i<host.size(); ++i) host[i]=random(rng)+(i%130==1?2.f:0.f);
  float *input,*out;
  check(cudaMalloc(&input,host.size()*sizeof(float)));
  check(cudaMalloc(&out,max_blocks*max_heads*128*sizeof(float)));
  check(cudaMemcpy(input,host.data(),host.size()*sizeof(float),cudaMemcpyHostToDevice));
  cudaStream_t stream; check(cudaStreamCreate(&stream));
  cudaEvent_t start,end;check(cudaEventCreate(&start));check(cudaEventCreate(&end));
  int groups,rows,splits,smem,threads;
  std::puts("groups,heads,splits,smem,threads,capacity,repeat,control_us,merge_us");
  while(std::scanf("%d%d%d%d%d",&groups,&rows,&splits,&smem,&threads)==5) {
    if(groups<1 || rows<1 || rows>max_heads || splits<1 || splits>16 ||
       groups*splits>max_blocks || smem<int(rows*130*sizeof(float)) || threads%32) return 2;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id=cudaLaunchAttributeClusterDimension; attrs[0].val.clusterDim={unsigned(splits),1,1};
    attrs[1].id=cudaLaunchAttributeClusterSchedulingPolicyPreference;
    attrs[1].val.clusterSchedulingPolicyPreference=cudaClusterSchedulingPolicySpread;
    cudaLaunchConfig_t cfg{};
    cfg.blockDim=dim3(threads);cfg.gridDim=dim3(groups*splits);cfg.dynamicSmemBytes=smem;
    cfg.attrs=attrs;cfg.numAttrs=2;cfg.stream=stream;
    cudaGraph_t graphs[2];cudaGraphExec_t execs[2];int capacity=0;
    for (int mode=0;mode<2;++mode) {
      auto fn=mode?grouped<true>:grouped<false>;
      check(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
      check(cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
      check(cudaOccupancyMaxActiveClusters(&capacity,fn,&cfg));
      check(cudaMemsetAsync(out,0xff,groups*rows*128*sizeof(float),stream));
      check(cudaLaunchKernelEx(&cfg,fn,input,out,rows));
      std::vector<float> got(groups*rows*128);
      check(cudaMemcpyAsync(got.data(),out,got.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
      check(cudaStreamSynchronize(stream));
      for (int g=0;g<groups;g++) for(int r=0;r<rows;r++) for(int d=0;d<128;d++) {
        float sum=0, norm=0;
        int owner=((r*128+d)/32)%splits;
        for(int s=mode?0:owner;s<(mode?splits:owner+1);s++){
          const float *p=host.data()+((g*splits+s)*rows+r)*130;
          float w=std::exp(p[0]);sum+=w*p[2+d];norm+=w*p[1];
        }
        if(!(std::abs(got[(g*rows+r)*128+d]-sum/norm)<2e-5f))return 3;
      }
      check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
      for(int j=0;j<30;j++) check(cudaLaunchKernelEx(&cfg,fn,input,out,rows));
      check(cudaStreamEndCapture(stream,&graphs[mode]));
      check(cudaGraphInstantiate(&execs[mode],graphs[mode],0));
    }
    for(int j=0;j<5;j++)for(auto e:execs)check(cudaGraphLaunch(e,stream));
    for(int rep=0;rep<7;rep++){
      float us[2];
      for(int j=0;j<2;j++){
        int mode=(rep+j)%2;check(cudaEventRecord(start,stream));
        check(cudaGraphLaunch(execs[mode],stream));check(cudaEventRecord(end,stream));
        check(cudaEventSynchronize(end));float ms;check(cudaEventElapsedTime(&ms,start,end));
        us[mode]=ms*1000/30;
      }
      std::printf("%d,%d,%d,%d,%d,%d,%d,%.9g,%.9g\n",groups,rows,splits,smem,threads,capacity,rep,us[0],us[1]);
    }
    for (int mode=0;mode<2;mode++){check(cudaGraphExecDestroy(execs[mode]));check(cudaGraphDestroy(graphs[mode]));}
  }
  check(cudaEventDestroy(start));check(cudaEventDestroy(end));check(cudaStreamDestroy(stream));
  check(cudaFree(input));check(cudaFree(out));
}
