// Host ABI for a diagnostic build of the pinned FlashMLA BF16 head-128 kernel.
#include "phase1_trace.cuh"

extern "C" void launch_dsa_stage_probe(int rows, int kv_rows, int a, int b, int c,
                                      void* q, void* kv, void* ids, void* lengths,
                                      void* out, void* max_logits, void* lse, void* records, void* stream) {
    SparseAttnFwdParams p{};
    p.s_q = rows; p.s_kv = kv_rows; p.h_q = 128; p.h_kv = 1;
    p.d_qk = 576; p.d_v = 512; p.topk = 2048;
    p.sm_scale = 1.0f / sqrtf(576.0f);
    p.sm_scale_div_log2 = p.sm_scale * CUDART_L2E_F;
    p.q = static_cast<cutlass::bfloat16_t*>(q);
    p.kv = static_cast<cutlass::bfloat16_t*>(kv);
    p.out = static_cast<cutlass::bfloat16_t*>(out);
    p.max_logits = static_cast<float*>(max_logits);
    p.lse = static_cast<float*>(lse);
    p.indices = static_cast<int*>(ids); p.topk_length = static_cast<int*>(lengths);
    p.stride_q_h_q = 576; p.stride_q_s_q = 128*576;
    p.stride_kv_s_kv = p.stride_kv_h_kv = 576;
    p.stride_indices_s_q = p.stride_indices_h_kv = 2048;
    p.stream = static_cast<cudaStream_t>(stream);
#if DSA_STAGE_TRACE
    p.stage_records = static_cast<unsigned long long*>(records);
    p.stage_rows[0] = a; p.stage_rows[1] = b; p.stage_rows[2] = c;
#endif
    sm100::prefill::sparse_fwd::head128::run_sparse_fwd_phase1_kernel<576>(p);
}
