// gpu.h — Metal pipeline ids (order = Lpipe_names in engine/metal.S)
#ifndef LLM_ASM_GPU_H
#define LLM_ASM_GPU_H

#define GP_SMOKE    0
#define GP_MATVEC   1
#define GP_EMBED    2
#define GP_RMSNORM  3
#define GP_ATTN     4 // attn_part
#define GP_ADD      5
#define GP_SILU     6
#define GP_AMERGE   7
#define GP_MATMUL   8 // batched prefill
#define GP_EMBEDB   9
#define GP_ROPEB    10
#define GP_KVSTOREB 11
#define GP_ATTNPF   12 // attn_prefill_128
#define GP_ATTNPF64 13 // attn_prefill_64
#define GP_MVADD    14 // matvec_q8_add (decode o / down + residual)
#define GP_MVQKV    15 // matvec_q8_qkv
#define GP_MVGLU    16 // matvec_q8_glu (gate, up, silu_mul)
#define GP_QKHEAD   17 // qk_head (QK-norm + RoPE + KV store)
#define GP_ARGMAX   18 // argmax_f32 (pipelined greedy decode)
#define GP_COUNT    19

// matvec kernels: MV_R rows per simdgroup (= MV_R in kernels/gpu.metal),
// GPU_MV_SG simdgroups per threadgroup -> GPU_MV_ROWS rows per threadgroup
#define GPU_MV_R    2
#define GPU_MV_SG   4
#define GPU_MV_TG   (GPU_MV_SG * 32)
#define GPU_MV_ROWS (GPU_MV_SG * GPU_MV_R)
#define GPU_MV_SH   3    // log2(GPU_MV_ROWS)

#endif
