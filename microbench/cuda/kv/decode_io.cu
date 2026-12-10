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
  int count=(tokens+63)/64;
  const int *table=pages+(blockIdx.z*gridDim.x+blockIdx.x)*count;
  volatile unsigned *qtile=tile+tile_tokens*words_per_token;
  const unsigned *query=q+(c/gridDim.x)*heads*64;
  unsigned sum=0;
  if(threadIdx.x==0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar):"memory");
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
  }
  __syncthreads();
  if(mode==Setup) setup_q(query,qtile,heads*64);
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
  cudaDeviceProp dev; check(cudaGetDeviceProperties(&dev,0));
  if(dev.major!=10) return 2;
  cudaStream_t stream; check(cudaStreamCreate(&stream));
  cudaEvent_t a,b; check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
  std::puts("groups,kvheads,heads,splits,tokens,rotate,smem,rep,empty,setup,read,joint,serial");
  int groups,kvheads,heads,splits,tokens,rotate,smem;
  while(std::scanf("%d%d%d%d%d%d%d",&groups,&kvheads,&heads,&splits,&tokens,&rotate,&smem)==7) {
    if(groups%kvheads || tokens<1 || heads<1 || heads>32 || splits<2 || groups<1 ||
       smem<int(4*(256*words_per_token+heads*64))) return 2;
    int ctas=groups*splits, np=(tokens+63)/64, pages=ctas*np/kvheads;
    size_t words=size_t(ctas)*np*64*words_per_token;
    int banks=rotate ? std::max(2,int((2LL*dev.l2CacheSize+words*4-1)/(words*4))) : 1;
    // Replay complete rotations so that even samples across graph boundaries evict.
    int launches=banks*((12+banks-1)/banks);
    unsigned *kv,*q,*out; int *table;
    check(cudaMalloc(&kv,words*banks*4)); check(cudaMalloc(&q,size_t(groups)*heads*256));
    check(cudaMalloc(&out,ctas*4)); check(cudaMalloc(&table,pages*4));
    initialize<<<1024,256,0,stream>>>(kv,words*banks);
    initialize<<<64,256,0,stream>>>(q,size_t(groups)*heads*64);
    std::vector<int> ids(pages);std::iota(ids.begin(),ids.end(),0);
    std::mt19937 rng(117);std::shuffle(ids.begin(),ids.end(),rng);
    check(cudaMemcpyAsync(table,ids.data(),pages*4,cudaMemcpyHostToDevice,stream));
    cudaLaunchAttribute attr{};attr.id=cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim={unsigned(splits),1,1};
    cudaLaunchConfig_t cfg{};cfg.blockDim=dim3(512);cfg.gridDim=dim3(splits,kvheads,groups/kvheads);
    cfg.dynamicSmemBytes=smem;cfg.stream=stream;cfg.attrs=&attr;cfg.numAttrs=1;
    check(cudaFuncSetAttribute(probe,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
    check(cudaFuncSetAttribute(probe,cudaFuncAttributeNonPortableClusterSizeAllowed,1));
    cudaGraph_t graphs[5];cudaGraphExec_t execs[5];
    for(int m=0;m<5;m++) {
      // Multi-tile runs need only the read arm.
      if(tokens>256 && m!=Read) continue;
      auto launch=[&](int bank) {
        check(cudaLaunchKernelEx(&cfg,probe,kv+bank*words,table,q,out,tokens,heads,kvheads,m));
      };
      launch(banks-1);
      std::vector<unsigned> got(ctas);
      check(cudaMemcpyAsync(got.data(),out,ctas*4,cudaMemcpyDeviceToHost,stream));
      check(cudaStreamSynchronize(stream));
      for(int c=0;c<ctas;c++){
        unsigned expected=0;
        if(m>=Read) for(int i=0;i<np;i++){
          int group=c/splits;
          int page=ids[((group/kvheads)*splits+c%splits)*np+i];
          size_t last=((size_t(page)*kvheads+group%kvheads)*64+std::min(64,tokens-i*64))*words_per_token-1;
          expected+=unsigned((banks-1)*words+last)*3u+1u;
        }
        if(m==Joint || m==Setup || m==Serial) expected+=unsigned((c/splits+1)*heads*64-1)*3u+1u;
        if(expected!=got[c]) { std::fprintf(stderr,"checksum mismatch at CTA %d\n",c);return 3; }
      }
      check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
      for(int j=0;j<launches;j++) launch(j%banks);
      check(cudaStreamEndCapture(stream,&graphs[m]));check(cudaGraphInstantiate(&execs[m],graphs[m],0));
      check(cudaGraphLaunch(execs[m],stream));
    }
    for(int rep=0;rep<7;rep++){
      float times[5]={};
      for(int j=0;j<5;j++){
        int m=(rep+j)%5;
        if(tokens>256 && m!=Read) continue;
        check(cudaEventRecord(a,stream));check(cudaGraphLaunch(execs[m],stream));
        check(cudaEventRecord(b,stream));check(cudaEventSynchronize(b));
        float ms;check(cudaEventElapsedTime(&ms,a,b));times[m]=ms*1000/launches;
      }
      std::printf("%d,%d,%d,%d,%d,%d,%d,%d",groups,kvheads,heads,splits,tokens,rotate,smem,rep);
      for(float t:times) std::printf(",%.9g",t);
      std::putchar('\n');
    }
    for(int m=0;m<5;m++) if(tokens<=256 || m==Read){
      check(cudaGraphExecDestroy(execs[m]));check(cudaGraphDestroy(graphs[m]));
    }
    check(cudaFree(kv));check(cudaFree(q));check(cudaFree(out));check(cudaFree(table));
  }
}
