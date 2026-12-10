#include <initializer_list>
// Paired L2-hot/streaming reads for the same per-CTA KV traffic.
// Every 16-byte load is consumed; the streaming ring exceeds the B200 L2.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CHECK(op) do{auto e=(op);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(2);}}while(0)
__global__ void kv(const uint4* input,unsigned* out,int packets,int ring){
  unsigned sum=threadIdx.x;
  for(int j=0;j<64;j++){
    size_t base=((size_t)j*gridDim.x+blockIdx.x)%ring*packets;
    for(int i=threadIdx.x;i<packets;i+=blockDim.x){
      uint4 v=input[base+i];
      sum+=v.x+v.y+v.z+v.w;
    }
  }
  out[blockIdx.x*blockDim.x+threadIdx.x]=sum;
}
int main(){
  uint4* in; unsigned* out;
  const size_t bytes=512ull<<20;
  CHECK(cudaMalloc(&in,bytes));CHECK(cudaMalloc(&out,148*128*4));CHECK(cudaMemset(in,1,bytes));
  cudaEvent_t a,b;CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&b));
  puts("blocks,packet_bytes,streaming,window,us,checksum");
  for(int blocks:{1,8,32,148})for(int packet:{16384,32768})for(int cold:{0,1}){
    // Offset the base between launches, including at low concurrency.
    int per_wave=64*blocks;
    int sets=cold?bytes/(per_wave*packet):1;
    if(sets<1)sets=1;
    for(int window=-1;window<7;window++){
      CHECK(cudaEventRecord(a));
      for(int i=0;i<64;i++){
        size_t pos=cold?(size_t((window+1)*64+i)%sets)*per_wave*packet/16:0;
        kv<<<blocks,128>>>(in+pos,out,packet/16,cold?int(bytes/packet-pos/(packet/16)):blocks);
      }
      CHECK(cudaEventRecord(b));CHECK(cudaEventSynchronize(b));
      float ms=0;unsigned checksum;CHECK(cudaEventElapsedTime(&ms,a,b));
      CHECK(cudaMemcpy(&checksum,out,sizeof(unsigned),cudaMemcpyDeviceToHost));
      if(window>=0)printf("%d,%d,%d,%d,%.9g,%u\n",blocks,packet,cold,window,ms*1000/(64*64),checksum);
    }
  }
}
