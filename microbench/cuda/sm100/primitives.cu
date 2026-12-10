// Independent BF16 attention service probes. The normalization probe starts
// from register-resident synthetic scores; there are no Q/K/V tensors here.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(call) do { cudaError_t err=(call); if(err!=cudaSuccess){fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(err));exit(2);} } while(0)

template<int Mode, int Width>
__global__ void scalar(float* dst,int repeats) {
  int id=blockIdx.x*blockDim.x+threadIdx.x;
  float x=0.125f+(threadIdx.x%16)*0.001f, l=0.0f, m=0.0f;
  for (int j=0;j<repeats;j++) {
    float scores[Width];
    float next=m;
    #pragma unroll
    for (int k=0;k<Width;k++) {
      float s=fmaf(x,0.0625f,((k*13+threadIdx.x+j)&31)*0.03125f);
      scores[k]=s;
      next=fmaxf(next,s);
    }
    float sum=0;
    #pragma unroll
    for (int k=0;k<Width;k++) {
      float s=scores[k]-next;
      if constexpr (Mode==3) {
        asm volatile("ex2.approx.ftz.f32 %0,%0;":"+f"(s));
      } else if constexpr (Mode==4) {
        s=fmaf(s,fmaf(s,0.25f,0.68f),1.0f);
      } else if constexpr (Mode==6) {
        s=exp2f(s);
        s=__bfloat162float(__float2bfloat16(s));
      } else if constexpr (Mode==12) {
        s=__bfloat162float(__float2bfloat16(s));
      }
      sum+=s;
    }
    l=Mode==6 ? l*exp2f(m-next)+sum : sum;
    m=next;
    x=fmaf(sum,1.0f/Width,0.125f);
  }
  dst[id]=l+x;
}

template<int Mode>
__global__ void traffic(const float* src,float* dst,const int* pages,int repeats,int elements) {
  int id=blockIdx.x*blockDim.x+threadIdx.x;
  float x=0;
  for(int j=0;j<repeats;j++){
    int index=(id+blockDim.x*gridDim.x*j)%elements;
    if constexpr(Mode==10) index=pages[index/32]*32+index%32;
    if constexpr(Mode==11) dst[index]=src[id]+j;
    else x+=src[index];
  }
  if constexpr(Mode!=11) dst[id]=x;
}

__global__ void dispatch() {}
template<class F>
void measure(const char* name,int ctas,int width,int repeats,float* dst,F launch) {
  cudaEvent_t a,b;
  CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
  launch(); CHECK(cudaDeviceSynchronize());
  for(int w=0;w<7;w++){
    CHECK(cudaEventRecord(a));
    for(int n=0;n<20;n++)launch();
    CHECK(cudaEventRecord(b));CHECK(cudaEventSynchronize(b));
    float ms,value; CHECK(cudaEventElapsedTime(&ms,a,b));
    CHECK(cudaMemcpy(&value,dst,sizeof(value),cudaMemcpyDeviceToHost));
    if(!std::isfinite(value))exit(3);
    printf("%s,%d,%d,%d,%d,%.9g,%.9g\n",name,ctas,width,repeats,w,ms*50,value);
  }
  CHECK(cudaEventDestroy(a));CHECK(cudaEventDestroy(b));
}
int main(){
  constexpr int elements=1<<26;
  float *src,*dst;int* pages;
  CHECK(cudaMalloc(&src,elements*sizeof(float))); CHECK(cudaMalloc(&dst,elements*sizeof(float)));
  CHECK(cudaMalloc(&pages,elements/32*sizeof(int)));
  CHECK(cudaMemset(src,0x3c,elements*sizeof(float)));CHECK(cudaMemset(dst,0,elements*sizeof(float)));
  std::vector<int> perm(elements/32);
  for(int i=0;i<elements/32;i++)perm[i]=(i*65537u)%(elements/32);
  CHECK(cudaMemcpy(pages,perm.data(),perm.size()*sizeof(int),cudaMemcpyHostToDevice));
  printf("probe,blocks,width,repeats,window,us,checksum\n");
  for(int c: {1,4,8,16,32,64,148}){
    measure("dispatch",c,0,1,dst,[&]{dispatch<<<c,32>>>();});
    for(int r:{8,32}){
#define ROW(name,mode,width) measure(name,c,width,r,dst,[&]{scalar<mode,width><<<c,128>>>(dst,r);})
      ROW("exp2",3,32); ROW("alu",4,32); ROW("reduce",5,32);
      ROW("online",6,128); ROW("online",6,32); ROW("cast",12,32);
#undef ROW
#define MEM(name,mode,n) measure(name,c,128,r,dst,[&]{traffic<mode><<<c,128>>>(src,dst,pages,r,n);})
      MEM("load",9,elements); MEM("gather",10,elements); MEM("append",11,elements);
#undef MEM
    }
  }
}
