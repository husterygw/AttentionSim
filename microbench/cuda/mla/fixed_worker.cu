// Offline probe only. The installed FlashInfer ABI builds TMA descriptors; the
// caller explicitly fixes the cubin, grid and one KV partition per worker.
#include <cuda.h>
#include <climits>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <flashInferMetaInfo.h>

using Meta = tensorrt_llm::kernels::TllmGenFmhaKernelMetaInfo;
struct Worker {
  Meta const* meta;
  CUmodule mod{};
  CUfunction fn{};
};
static thread_local std::string error;
static void check(CUresult status) {
  if (status == CUDA_SUCCESS) return;
  const char* msg = nullptr;
  cuGetErrorString(status, &msg);
  throw std::runtime_error(msg ? msg : "CUDA driver error");
}
extern "C" const char* worker_error() { return error.c_str(); }
extern "C" Worker* worker_open(char const* path, char const* name) {
  try {
    for (auto const& m : tensorrt_llm::kernels::sTllmGenFmhaKernelMetaInfos) {
      if (std::strcmp(name, m.mFuncName)) continue;
      Worker w{&m};
      check(cuModuleLoad(&w.mod, path));
      check(cuModuleGetFunction(&w.fn, w.mod, name));
      check(cuFuncSetAttribute(w.fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, m.mSharedMemBytes));
      return new Worker(w);
    }
    throw std::runtime_error("fixed worker absent from metadata");
  } catch (std::exception const& e) {error=e.what(); return nullptr;}
}
extern "C" void worker_close(Worker* w) { if(w) { cuModuleUnload(w->mod); delete w; } }
extern "C" int worker_launch(Worker* w, int b, int h, int k, int pages, int stride,
                             void* q, void* cache, void* table, void* lens, void* out,
                             CUstream stream) {
  try {
    auto const& m=*w->meta;
    TllmGenFmhaRunnerParams r{};
    r.qPtr=q; r.kPtr=cache; r.vPtr=cache; r.oPtr=out;
    r.kvPageIdxPtr=static_cast<int*>(table); r.seqLensKvPtr=static_cast<int*>(lens);
    r.mNumHeadsQ=h; r.mNumHeadsQPerKv=h; r.mNumHeadsKv=1;
    r.mHeadDimQk=576; r.mHeadDimV=512; r.mBatchSize=b;
    r.mMaxSeqLenQ=1; r.mSumOfSeqLensQ=b; r.mMaxSeqLenKv=k;
    r.mMaxNumPagesPerSeqKv=stride; r.mNumPagesInMemPool=pages;
    r.mNumTokensPerPage=64; r.mQkvLayout=QkvLayout::PagedKv;
    r.qStrideTokens=h*576; r.qStrideHeads=576;
    r.kStrideKeysValues=r.vStrideKeysValues=576;
    r.kStrideBatch=r.vStrideBatch=r.kStrideHeads=r.vStrideHeads=64*576;
    r.mUsesSharedPagedKvIdx=true; r.mMultiProcessorCount=148;
    r.outputScale=r.mScaleSfKv=r.mScaleSfO=1.f;
    r.scaleSoftmaxLog2=std::log2(std::exp(1.f))/std::sqrt(192.f);
    r.mChunkedAttentionSize=r.mAttentionWindowSize=INT_MAX;
    auto p=KernelParams::setKernelParams(r,m,1,1);
    void* args[]={&p};
    unsigned peers=m.m2CtaMma ? 2 : 1;
    CUlaunchAttribute attr{};
    attr.id=CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attr.value.clusterDim={peers,1,1};
    CUlaunchConfig cfg{};
    cfg.gridDimX=peers;
    cfg.gridDimY=peers==2 ? 1 : (h/std::min(h,m.mStepQ))*(512/m.mHeadDimPerCtaV);
    cfg.gridDimZ=b; cfg.blockDimX=m.mThreadsPerCTA; cfg.blockDimY=cfg.blockDimZ=1;
    cfg.sharedMemBytes=m.mSharedMemBytes; cfg.hStream=stream;
    cfg.attrs=&attr; cfg.numAttrs=1;
    check(cuLaunchKernelEx(&cfg,w->fn,args,nullptr));
    return 0;
  } catch(std::exception const& e) {error=e.what(); return -1;}
}
