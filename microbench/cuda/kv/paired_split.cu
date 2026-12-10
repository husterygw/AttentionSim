// BF16 packed HND pages. Each cluster serves one batch/KV-head group.
// The five controls share the launch, address layout, output and dynamic SMEM.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

static void check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr,"%s\n",cudaGetErrorString(err));
    std::exit(1);
  }
}
enum Mode { Empty, Setup, Read, Joint, Serial };
constexpr int words_per_token=128, page_tokens=64, tile_tokens=256;
__global__ void initialize(unsigned *ptr, size_t n) {
  for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)
    ptr[i]=unsigned(i)*3u+1u;
}
__device__ void setup_q(const unsigned *q, volatile unsigned *tile, int words) {
  for(int i=threadIdx.x;i<words;i+=blockDim.x) tile[i]=q[i];
  __syncthreads();
}
// The elected issuer uses asynchronous bulk global-to-CTA shared copies. The
// dependent wait in Serial intentionally moves Q setup after KV completion.
__global__ void probe(const unsigned *kv,const int *pages,const unsigned *q,unsigned *out,
                      int tokens,int heads,int kvheads,int mode) {
  extern __shared__ __align__(128) unsigned tile[];
  __shared__ __align__(8) unsigned long long barrier;
  const unsigned bar=__cvta_generic_to_shared(&barrier);
  const int c=(blockIdx.z*gridDim.y+blockIdx.y)*gridDim.x+blockIdx.x;
  // Both schedules index the same physical page table. Assign whole tiles and
  // predicate the last rank, including ranks with no valid work.
  const int count=(tokens+63)/64;
  const int width=((tokens+gridDim.x*256-1)/(gridDim.x*256))*256;
  const int begin=blockIdx.x*width;
  const int *table=pages+blockIdx.z*count+min(begin/64,count);
  tokens=max(0,min(tokens-begin,width));
  volatile unsigned *qtile=tile+tile_tokens*words_per_token;
  const unsigned *query=q+(c/gridDim.x)*heads*64;
  unsigned sum=0;
  if(threadIdx.x==0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar):"memory");
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
  }
  __syncthreads();
  if(mode==Setup || (tokens==0 && mode==Joint)) setup_q(query,qtile,heads*64);
  if(mode>=Read) {
    for(int first=0;first<tokens;first+=tile_tokens) {
      const int valid=min(tile_tokens,tokens-first);
      if(threadIdx.x==0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     ::"r"(bar),"r"(valid*512):"memory");
        for(int j=0;j<valid;j+=64) {
          int page=table[(first+j)/64];
          auto src=kv+(size_t(page)*kvheads+blockIdx.y)*64*words_per_token;
          unsigned dst=__cvta_generic_to_shared(tile+j*words_per_token);
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       ::"r"(dst),"l"(src),"r"(min(valid-j,64)*512),"r"(bar):"memory");
        }
      }
      if(first==0 && mode==Joint) setup_q(query,qtile,heads*64);
      if(threadIdx.x==0) {
        unsigned ready;
        do {
          asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                       :"=r"(ready):"r"(bar),"r"((first/tile_tokens)&1):"memory");
        } while(!ready);
        for(int j=0;j<valid;j+=64) sum+=tile[min(j+64,valid)*words_per_token-1];
      }
      // Make the serial ordering visible to all Q producer threads.
      if(first==0 && mode==Serial) { __syncthreads(); setup_q(query,qtile,heads*64); }
    }
  }
  if(threadIdx.x==0) {
    if(mode==Setup || mode==Joint || mode==Serial) sum+=qtile[heads*64-1];
    out[c]=sum;
  }
}
int main() {
  cudaStream_t stream;check(cudaStreamCreate(&stream));
  cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));
  std::puts("groups,kvheads,heads,length,seed,smem,splits,rep,empty,setup,read,joint");
  int groups,kvheads,heads,length,seed,smem;
  while(std::scanf("%d%d%d%d%d%d",&groups,&kvheads,&heads,&length,&seed,&smem)==6){
    if(groups<1 || kvheads<1 || groups%kvheads || heads<1 || heads>32 || length<1 ||
       smem<int(4*(256*words_per_token+heads*64))) return 2;
    const int np=(length+63)/64, batch=groups/kvheads;
    size_t words=size_t(groups)*np*64*words_per_token;
    unsigned *kv,*q,*out; int *table;
    check(cudaMalloc(&kv,words*4));check(cudaMalloc(&q,size_t(groups)*heads*256));
    check(cudaMalloc(&out,groups*4*4));check(cudaMalloc(&table,batch*np*4));
    initialize<<<1024,256,0,stream>>>(kv,words);
    initialize<<<64,256,0,stream>>>(q,size_t(groups)*heads*64);
    std::vector<int> ids(batch*np);std::iota(ids.begin(),ids.end(),0);
    std::mt19937 rng(seed);std::shuffle(ids.begin(),ids.end(),rng);
    check(cudaMemcpyAsync(table,ids.data(),ids.size()*4,cudaMemcpyHostToDevice,stream));
    check(cudaFuncSetAttribute(probe,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
    check(cudaFuncSetAttribute(probe,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
    cudaGraph_t graph[2][4];cudaGraphExec_t exec[2][4];
    for(int i=0;i<2;i++){
      int splits=2<<i, width=((length+splits*256-1)/(splits*256))*256;
      cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeClusterDimension;
      attr.val.clusterDim={unsigned(splits),1,1};
      cudaLaunchConfig_t cfg{};cfg.blockDim=dim3(512);cfg.gridDim=dim3(splits,kvheads,batch);
      cfg.dynamicSmemBytes=smem;cfg.stream=stream;cfg.attrs=&attr;cfg.numAttrs=1;
      for(int mode=0;mode<4;mode++){
        auto launch=[&](){check(cudaLaunchKernelEx(&cfg,probe,kv,table,q,out,length,heads,kvheads,mode));};
        launch();
        std::vector<unsigned> got(groups*splits);
        check(cudaMemcpyAsync(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for(int c=0;c<groups*splits;c++){
          int group=c/splits,begin=(c%splits)*width,end=std::min(length,begin+width);
          unsigned ref=0;
          if(mode>=Read) for(int j=begin;j<end;j+=64){
            int page=ids[(group/kvheads)*np+j/64];
            size_t last=((size_t(page)*kvheads+group%kvheads)*64+std::min(end-j,64))*words_per_token-1;
            ref+=unsigned(last)*3u+1u;
          }
          if(mode==Setup || mode==Joint)ref+=unsigned((group+1)*heads*64-1)*3u+1u;
          if(ref!=got[c]) {std::fprintf(stderr,"paired checksum at %d\n",c);return 3;}
        }
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        for(int j=0;j<20;j++)launch();
        check(cudaStreamEndCapture(stream,&graph[i][mode]));
        check(cudaGraphInstantiate(&exec[i][mode],graph[i][mode],0));
        check(cudaGraphLaunch(exec[i][mode],stream));
      }
    }
    for(int rep=0;rep<7;rep++){
      float times[2][4];
      for(int k=0;k<4;k++){
        int m=(k+rep)%4;
        for(int j=0;j<2;j++){
          int i=(rep+j+k)%2;
          check(cudaEventRecord(a,stream));check(cudaGraphLaunch(exec[i][m],stream));
          check(cudaEventRecord(b,stream));check(cudaEventSynchronize(b));
          float ms;check(cudaEventElapsedTime(&ms,a,b));times[i][m]=ms*1000/20;
        }
      }
      for(int i=0;i<2;i++){
        std::printf("%d,%d,%d,%d,%d,%d,%d,%d",groups,kvheads,heads,length,seed,smem,2<<i,rep);
        for(float t:times[i])std::printf(",%.9g",t);
        std::putchar('\n');
      }
    }
    for(int i=0;i<2;i++)for(int m=0;m<4;m++){
      check(cudaGraphExecDestroy(exec[i][m]));check(cudaGraphDestroy(graph[i][m]));
    }
    check(cudaFree(kv));check(cudaFree(q));check(cudaFree(out));check(cudaFree(table));
  }
  check(cudaEventDestroy(a));check(cudaEventDestroy(b));check(cudaStreamDestroy(stream));
}
