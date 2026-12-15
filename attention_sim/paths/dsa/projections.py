"""Common BF16 stages of the TP1, H=128 V3.2 worker."""

from attention_sim.microarch.auxiliary import head_bmm, vector
from attention_sim.microarch.projections import worker_bf16


def stages(rows, *, decode=False, sparse=True, transfers=None):
    # Both latent normalizations, main/index rotary lanes, paged cache
    # publication and initialization of 2048 int32 candidate IDs.
    norm = vector(rows * (4 * (2112 + 128) + 2048 * 4 + 576 * 2 + 132), rows * (2112 + 128) * 8)
    # Q absorb is a batched matrix multiplication. The fused query kernel
    # also rotates the index query and writes its FP8 payload and scale.
    query = vector(rows * (4 * 128 * 512 + (2 + 1) * 64 * 128 + 4 * 64), rows * 64 * 128 * 8)
    heads = head_bmm(rows)
    result = dict(input_proj=worker_bf16(rows, 2112, 7168), q_absorb=heads["q_absorb"])
    result["fused_norm_rope" if decode else "norm_rope_cache"] = norm
    result["fused_q" if decode else "fused_q_absorbed"] = query
    if sparse:
        result["concat_q" if decode else "sparse_q_concat"] = vector(rows * 128 * 576 * 4)
        result["v_up"] = heads["v_up"]
    else:
        result["expanded_q_concat"] = rows * 128 * 192 * 4 / transfers["strided_bytes_us"]
        result["expanded_k_concat"] = vector(rows * (128 * (128 + 192) + 64) * 2)
        result["output_copy"] = vector(rows * 128 * 128 * 4)
    return result
