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
// Q4 weights (.asmbin v4): same kernels per weight type; Q4_0 = Q8 id + list
// below, chosen per projection group by GPIPE (engine/forward_gpu.S)
#define GP_MATVEC_Q40 19
#define GP_MVADD_Q40  20
#define GP_MVQKV_Q40  21
#define GP_MVGLU_Q40  22
#define GP_MATMUL_Q40 23
#define GP_MATVEC_Q4K 24
#define GP_MVADD_Q4K  25
#define GP_MVQKV_Q4K  26
#define GP_MVGLU_Q4K  27
#define GP_MATMUL_Q4K 28
#define GP_EMBED_Q40  29
#define GP_EMBEDB_Q40 30
// Qwen3.5 (.asmbin v3, engine/forward35_gpu.S)
#define GP_QKROT    31 // qk_head_rot (partial RoPE)
#define GP_SIGMUL   32 // sigmoid_mul (attention output gate)
#define GP_DN       33 // deltanet_step
#define GP_COUNT    34

// matvec kernels: MV_R rows per simdgroup (= MV_R in kernels/gpu.metal),
// GPU_MV_SG simdgroups per threadgroup -> GPU_MV_ROWS rows per threadgroup
#define GPU_MV_R    2
#define GPU_MV_SG   4
#define GPU_MV_TG   (GPU_MV_SG * 32)
#define GPU_MV_ROWS (GPU_MV_SG * GPU_MV_R)
#define GPU_MV_SH   3    // log2(GPU_MV_ROWS)

// kernel arguments (engine/forward_gpu.S, engine/forward35_gpu.S; x19 = g_m)
.macro ARGF field, idx                  // buffer at the address in field
    ldr     x0, [x19, #\field]
    mov     x1, #\idx
    bl      _gpu_arg
.endm
.macro ARGR reg, idx                    // buffer at the address in reg
    mov     x0, \reg
    mov     x1, #\idx
    bl      _gpu_arg
.endm
.macro U32F field, idx                  // 8-byte field, low 32 bits
    ldr     x0, [x19, #\field]
    mov     x1, #\idx
    bl      _gpu_u32
.endm
.macro W32F field, idx                  // 4-byte field (f32 bits)
    ldr     w0, [x19, #\field]
    mov     x1, #\idx
    bl      _gpu_u32
.endm
.macro U32R reg, idx
    mov     x0, \reg
    mov     x1, #\idx
    bl      _gpu_u32
.endm

#endif
