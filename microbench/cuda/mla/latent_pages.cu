#include <cuda_runtime.h>
#include <cstdint>
// Two independent page transfers in flight; one issuer per CTA. The checksum
// after the completion barrier includes a value from every physical page.
#ifndef MLA_ELEMENT_BYTES
#define MLA_ELEMENT_BYTES 2
#endif
static constexpr int words=64*576*MLA_ELEMENT_BYTES/sizeof(unsigned);
__global__ void paged(const unsigned* kv,const int* table,unsigned* out,int pages) {
  extern __shared__ __align__(128) unsigned buf[];
  __shared__ __align__(8) unsigned long long barriers[2];
  if(threadIdx.x) return;
  unsigned bar[2];
  for(int s=0;s<2;++s) {
    bar[s]=__cvta_generic_to_shared(barriers+s);
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(bar[s]):"memory");
  }
  asm volatile("fence.proxy.async.shared::cta;":::"memory");
  unsigned sum=0;
  for(int i=0;i<pages+2;++i){
    int s=i%2;
    if(i>=2){
      unsigned ok;
      do { asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p;}"
           :"=r"(ok):"r"(bar[s]),"r"(((i-2)/2)&1):"memory"); }while(!ok);
      sum+=buf[s*words+words-1];
    }
    if(i<pages){
      auto src=kv+size_t(table[blockIdx.x*pages+i])*words;
      auto dst=unsigned(__cvta_generic_to_shared(buf+s*words));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(bar[s]),"r"(4*words):"memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                   ::"r"(dst),"l"(src),"r"(4*words),"r"(bar[s]):"memory");
    }
  }
  out[blockIdx.x]=sum;
}
extern "C" int initialize_pages() {
  return cudaFuncSetAttribute(paged,cudaFuncAttributeMaxDynamicSharedMemorySize,8*words);
}
extern "C" int read_pages(void* kv,void* ids,void* out,int n,int pages,cudaStream_t stream) {
  paged<<<n,32,8*words,stream>>>((unsigned*)kv,(int*)ids,(unsigned*)out,pages);
  return cudaGetLastError();
}
