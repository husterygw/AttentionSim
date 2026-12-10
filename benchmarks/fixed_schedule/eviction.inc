// One sweep reads twice the device L2 capacity. Each warp consumes all words;
// the kernel result is externally visible. Its execution is outside timing.
__global__ void condition_l2(const unsigned* input, unsigned* checksum, int count) {
  unsigned sum=0;
  for(int i=blockDim.x*blockIdx.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x){
    unsigned v;
    asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(v):"l"(input+i));
    sum+=v;
  }
  checksum[blockIdx.x*blockDim.x+threadIdx.x]=sum;
}
