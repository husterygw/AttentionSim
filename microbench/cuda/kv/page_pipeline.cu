#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

static void check(cudaError_t status) {
  if (status != cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(status)); std::exit(1); }
}
constexpr int words_per_token=128, words_per_page=64*words_per_token;
struct Stages { unsigned long long first, steady, drain; };

__global__ void initialize(unsigned* dst,size_t size) {
  for(size_t j=size_t(blockIdx.x)*blockDim.x+threadIdx.x;j<size;j+=size_t(gridDim.x)*blockDim.x)
    dst[j]=3u*unsigned(j)+1u;
}

template<bool Record>
__global__ void transfer(const unsigned* kv,const int* pages,unsigned* out,Stages* stages,
                         int length,int depth) {
  extern __shared__ __align__(128) unsigned buffer[];
  __shared__ __align__(8) unsigned long long barriers[4];
  if(threadIdx.x) return;
  const int splits=gridDim.x, group=blockIdx.z*gridDim.y+blockIdx.y;
  const int c=group*splits+blockIdx.x, np=(length+63)/64;
  const int width=((length+splits*256-1)/(splits*256))*256;
  const int begin=blockIdx.x*width, valid=max(0,min(length-begin,width));
  const int count=(valid+63)/64;
  const int *table=pages+blockIdx.z*np+min(begin/64,np);
  unsigned bar[4];
  for(int slot=0;slot<depth;slot++) {
    bar[slot]=__cvta_generic_to_shared(barriers+slot);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar[slot]):"memory");
  }
  asm volatile("fence.proxy.async.shared::cta;":::"memory");
  unsigned checksum=0;
  unsigned long long t0=0,first=0,last_issue=0;
  if constexpr(Record) t0=clock64();
  for(int tick=0;depth>0 && tick<count+depth;tick++) {
    const int slot=tick%depth;
    if(tick>=depth) {
      const int page=tick-depth;
      unsigned ready;
      do {
        asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p;}"
                     :"=r"(ready):"r"(bar[slot]),"r"((page/depth)&1):"memory");
      }while(!ready);
      const int tokens=min(valid-page*64,64);
      checksum+=buffer[slot*words_per_page+tokens*words_per_token-1];
      if constexpr(Record) if(page==0)first=clock64();
    }
    if(tick<count) {
      int bytes=min(valid-tick*64,64)*512;
      auto src=kv+(size_t(table[tick])*gridDim.y+blockIdx.y)*words_per_page;
      unsigned dst=__cvta_generic_to_shared(buffer+slot*words_per_page);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar[slot]),"r"(bytes):"memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                    ::"r"(dst),"l"(src),"r"(bytes),"r"(bar[slot]):"memory");
      if constexpr(Record) if(tick==count-1)last_issue=clock64();
    }
  }
  if constexpr(Record) {
    const auto end=clock64();
    if(count) { const auto middle=max(first,last_issue); stages[c]={first-t0,middle-first,end-middle}; }
    else stages[c]={0,0,0};
  }
  out[c]=checksum;
}

int main() {
  cudaStream_t stream;check(cudaStreamCreate(&stream));
  cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));
  cudaDeviceProp dev;check(cudaGetDeviceProperties(&dev,0));
  std::puts("groups,kvheads,qt,splits,length,rotate,seed,depth,rep,us,first_cycles,steady_cycles,drain_cycles");
  int groups,heads,qt,splits,length,rotate,seed;
  while(std::scanf("%d%d%d%d%d%d%d",&groups,&heads,&qt,&splits,&length,&rotate,&seed)==7){
    if(groups<1 || heads<1 || groups%heads || length<1 || !(splits==2||splits==4||splits==8))return 2;
    int np=(length+63)/64,ctas=groups*splits;
    size_t words=size_t(groups)*np*words_per_page;
    int banks=rotate?std::max(2,int((2LL*dev.l2CacheSize+words*4-1)/(words*4))):1;
    int launches=banks*((16+banks-1)/banks);
    unsigned *kv,*out;int* table; Stages* stamps;
    check(cudaMalloc(&kv,words*banks*4));check(cudaMalloc(&out,ctas*4));
    check(cudaMalloc(&stamps,ctas*sizeof(Stages)));
    std::vector<int> ids(groups/heads*np);std::iota(ids.begin(),ids.end(),0);
    std::mt19937 rng(seed);std::shuffle(ids.begin(),ids.end(),rng);
    check(cudaMalloc(&table,ids.size()*4));check(cudaMemcpyAsync(table,ids.data(),ids.size()*4,cudaMemcpyHostToDevice,stream));
    initialize<<<1024,256,0,stream>>>(kv,words*banks);
    int smem=qt==8?174872:qt==16?183576:200984;
    for(auto fn : std::array<decltype(&transfer<true>),2>{transfer<true>,transfer<false>}) {
      check(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
      check(cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
    }
    cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={unsigned(splits),1,1};
    cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(splits,heads,groups/heads);cfg.blockDim=dim3(512);
    cfg.attrs=&attr;cfg.numAttrs=1;cfg.stream=stream;cfg.dynamicSmemBytes=smem;
    std::array<int,4> depths={0,1,2,4};
    cudaGraph_t graphs[4];cudaGraphExec_t execs[4];
    for(int m=0;m<4;m++){
      auto launch=[&](int bank){check(cudaLaunchKernelEx(&cfg,transfer<false>,kv+bank*words,table,out,stamps,length,depths[m]));};
      launch(banks-1);
      std::vector<unsigned> got(ctas);
      check(cudaMemcpyAsync(got.data(),out,ctas*4,cudaMemcpyDeviceToHost,stream));
      check(cudaStreamSynchronize(stream));
      for(int c=0;c<ctas;c++){
        const int group=c/splits,width=((length+splits*256-1)/(splits*256))*256;
        const int begin=(c%splits)*width,end=std::min(length,begin+width);
        unsigned ref=0;
        for(int j=begin;depths[m] && j<end;j+=64){
          int page=ids[(group/heads)*np+j/64];
          size_t last=((size_t(page)*heads+group%heads)*64+std::min(end-j,64))*words_per_token-1;
          ref+=3u*unsigned((banks-1)*words+last)+1u;
        }
        if(got[c]!=ref){std::fprintf(stderr,"checksum failed at CTA %d\n",c);return 3;}
      }
      check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
      for(int j=0;j<launches;j++)launch(j%banks);
      check(cudaStreamEndCapture(stream,&graphs[m]));check(cudaGraphInstantiate(&execs[m],graphs[m],0));
      check(cudaGraphLaunch(execs[m],stream));
    }
    for(int rep=0;rep<7;rep++)for(int j=0;j<4;j++){
      int m=(rep+j)%4;
      check(cudaEventRecord(a,stream));check(cudaGraphLaunch(execs[m],stream));check(cudaEventRecord(b,stream));
      check(cudaEventSynchronize(b));float ms;check(cudaEventElapsedTime(&ms,a,b));
      Stages longest{};
      if(m) {
        // A separate instrumented launch preserves the graph timing boundary.
        check(cudaLaunchKernelEx(&cfg,transfer<true>,kv,table,out,stamps,length,depths[m]));
        std::vector<Stages> got(ctas);
        check(cudaMemcpyAsync(got.data(),stamps,ctas*sizeof(Stages),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for(auto t:got) if(t.first+t.steady+t.drain>longest.first+longest.steady+longest.drain)longest=t;
      }
      std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%.9g,%llu,%llu,%llu\n",
        groups,heads,qt,splits,length,rotate,seed,depths[m],rep,ms*1000/launches,longest.first,longest.steady,longest.drain);
    }
    for(int m=0;m<4;m++){check(cudaGraphExecDestroy(execs[m]));check(cudaGraphDestroy(graphs[m]));}
    check(cudaFree(kv));check(cudaFree(out));check(cudaFree(stamps));check(cudaFree(table));
  }
  check(cudaStreamDestroy(stream));check(cudaEventDestroy(a));check(cudaEventDestroy(b));
}
