// Reserve the observed dynamic SMEM and block size, then pass an operand
// through one producer/consumer barrier. Measures residency and a handoff.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#define CUDA_OK(x) do { auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e)); return 1;} }while(0)
__global__ void handoff(float* out) {
  extern __shared__ float ring[];
  int i=threadIdx.x;
  ring[i]=float(blockIdx.x+i);
  __syncthreads();
  if(i==0) out[blockIdx.x]=ring[(blockIdx.x+1)%blockDim.x];
}
int main(int argc,char** argv){
 if(argc!=3)return 2;
 int threads=atoi(argv[1]), smem=atoi(argv[2]);
 CUDA_OK(cudaFuncSetAttribute(handoff,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
 float* out; CUDA_OK(cudaMalloc(&out,65536*sizeof(float)));
 cudaStream_t st;CUDA_OK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
 for(int blocks:{1,32,148,296,592,1184,4096,16384,65536}){
  cudaGraph_t graph; cudaGraphExec_t exec;
  CUDA_OK(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));
  for(int i=0;i<30;i++)handoff<<<blocks,threads,smem,st>>>(out);
  CUDA_OK(cudaStreamEndCapture(st,&graph)); CUDA_OK(cudaGraphInstantiate(&exec,graph,0));
  for(int i=0;i<5;i++)CUDA_OK(cudaGraphLaunch(exec,st));
  cudaEvent_t a,b;CUDA_OK(cudaEventCreate(&a));CUDA_OK(cudaEventCreate(&b));
  for(int i=0;i<7;i++){CUDA_OK(cudaEventRecord(a,st));CUDA_OK(cudaGraphLaunch(exec,st));CUDA_OK(cudaEventRecord(b,st));CUDA_OK(cudaEventSynchronize(b));float ms;CUDA_OK(cudaEventElapsedTime(&ms,a,b));printf("%d,%d,%d,%d,%.9f\n",threads,smem,blocks,i,ms*1000/30);}
  CUDA_OK(cudaGraphExecDestroy(exec));CUDA_OK(cudaGraphDestroy(graph));CUDA_OK(cudaEventDestroy(a));CUDA_OK(cudaEventDestroy(b));
 }
 CUDA_OK(cudaStreamDestroy(st));CUDA_OK(cudaFree(out));
}
