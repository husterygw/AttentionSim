// Matched warp-role controls. This probes mma.sync issue, not tcgen05/TMA.
#include <cuda_runtime.h>
#include <cmath>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { auto rc=(call); if (rc!=cudaSuccess) { \
  fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(rc)); exit(2); } } while(0)

template<int Mask>
__global__ void roles(const float* src, float* dst, float* sums, int steps) {
  int lane=threadIdx.x%32, warp=threadIdx.x/32;
  float x=0.2f+lane*0.001f;
  if ((Mask&1) && warp<2) {
    unsigned int a=0x3f003f00u; // two BF16 halves
    float b=x,c=x,d=x;
    for (int j=0;j<steps;++j) {
      #pragma unroll
      for(int k=0;k<8;++k)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%4,%4}, {%0,%1,%2,%3};"
                     : "+f"(x), "+f"(b), "+f"(c), "+f"(d) : "r"(a));
    }
    x+=b+c+d;
  }
  if ((Mask&2) && warp>=2 && warp<4) {
    for (int j=0;j<steps;++j) {
      #pragma unroll
      for(int k=0;k<8;++k) {
        x*=-0.5f;
        asm volatile("ex2.approx.ftz.f32 %0,%0;":"+f"(x));
      }
    }
  }
  if ((Mask&4) && warp>=4) {
    for (int j=0;j<steps;++j) {
      int i=((blockIdx.x*steps+j)*64+threadIdx.x-128);
      float v=src[i];
      dst[i]=v+1.f;
      x+=v;
    }
  }
  sums[blockIdx.x*blockDim.x+threadIdx.x]=x;
}

template<int Mask>
void sample(float* src,float* dst,float* sums,int n,int steps) {
  cudaEvent_t start,stop;
  CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
  roles<Mask><<<n,192>>>(src,dst,sums,steps);
  for(int window=0;window<7;++window) {
    CHECK(cudaEventRecord(start));
    for(int j=0;j<30;++j) roles<Mask><<<n,192>>>(src,dst,sums,steps);
    CHECK(cudaEventRecord(stop)); CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms,start,stop));
    printf("%d,%d,%d,%d,%.9g\n",Mask,n,steps,window,ms*1000/30);
  }
  float h[192];
  CHECK(cudaMemcpy(h,sums,sizeof h,cudaMemcpyDeviceToHost));
  for(float value:h) if(!std::isfinite(value)) exit(3);
  CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
}
int main() {
  cudaDeviceProp device;
  CHECK(cudaGetDeviceProperties(&device,0));
  if (device.major!=10 || device.multiProcessorCount!=148) return 4;
  float *src,*dst,*sums;
  size_t bytes=148*2048*64*sizeof(float);
  CHECK(cudaMalloc(&src,bytes)); CHECK(cudaMalloc(&dst,bytes));
  CHECK(cudaMalloc(&sums,148*192*sizeof(float))); CHECK(cudaMemset(src,0,bytes));
  puts("mask,ctas,steps,window,us");
  for (int n : {4,32,64,96,148}) for(int k : {512,2048}) {
    sample<1>(src,dst,sums,n,k); sample<2>(src,dst,sums,n,k); sample<4>(src,dst,sums,n,k);
    sample<3>(src,dst,sums,n,k); sample<5>(src,dst,sums,n,k); sample<6>(src,dst,sums,n,k);
    sample<7>(src,dst,sums,n,k);
  }
  CHECK(cudaFree(src)); CHECK(cudaFree(dst)); CHECK(cudaFree(sums));
}
