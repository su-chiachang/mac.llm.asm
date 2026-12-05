// ============================================================================
// forward.S — Qwen3 decoder forward pass for one token (port of the dense
// path of shared/transformer.asm; same op order as scripts/verify_ref.py):
//   x = embed[tok]
//   per layer: h = rmsnorm(x); q,k,v = W h; q,k = rmsnorm per head (QK-norm);
//              RoPE(q,k); cache k,v; att = GQA softmax(q.K * scale) V;
//              x += Wo att; h = rmsnorm(x); x += Wd (silu(Wg h) * Wu h)
//   logits = embed^T rmsnorm(x)        (tied LM head)
//
//   _transformer_forward(u64 token, u64 pos, u64 want_logits)
//   _attn_range(u64 layer, u64 pos, u64 h0, u64 h1)   GQA heads h0..h1-1
// ============================================================================

#include "engine.h"

    .text

// MATMUL wfield_or_reg, outfield, kfield, rowsfield   (x23 = layer base)
.macro LMATMUL wofs, out, kf, rf
    ldr     x9, [x19, #\wofs]
    add     x0, x23, x9
    ldr     x1, [x19, #\out]
    ldr     x2, [x19, #\kf]
    ldr     x3, [x19, #\rf]
    bl      _par_matmul
.endm

.macro QUANT buf, kf
    ldr     x0, [x19, #\buf]
    ldr     x1, [x19, #\kf]
    bl      _quantize_x_q8_0
.endm

// per-head rmsnorm in place: base field, count field, norm weight offset field
.macro HEADNORM buf, cntf, wofs
    ldr     x24, [x19, #\buf]
    ldr     x25, [x19, #\cntf]
    ldr     x9, [x19, #\wofs]
    add     x26, x23, x9
1:  mov     x0, x24
    mov     x1, x24
    mov     x2, x26
    ldr     x3, [x19, #M_HD]
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    ldr     x9, [x19, #M_HD]
    add     x24, x24, x9, lsl #2
    subs    x25, x25, #1
    b.ne    1b
.endm

// copy one token's per-head vectors into the cache: src field, cache field
.macro KVSTORE src, cache
    ldr     x9, [x19, #\cache]
    ldr     x10, [x19, #M_KV_LBYTES]
    madd    x9, x22, x10, x9            // + layer * LB
    ldr     x10, [x19, #M_HD]
    lsl     x10, x10, #2                // head bytes
    madd    x9, x20, x10, x9            // + pos * head bytes
    ldr     x11, [x19, #\src]
    ldr     x12, [x19, #M_NKV]
    ldr     x13, [x19, #M_KV_HBYTES]
1:  mov     x14, x9
    mov     x15, x10
2:  ld1     {v0.4s, v1.4s}, [x11], #32
    st1     {v0.4s, v1.4s}, [x14], #32
    subs    x15, x15, #32
    b.ne    2b
    add     x9, x9, x13
    subs    x12, x12, #1
    b.ne    1b
.endm

FUNC(transformer_forward)
    ADDR    x9, _g_use_gpu
    ldr     x9, [x9]
    cbz     x9, 1f
    b       _gpu_forward                // --gpu: Metal path (engine/forward_gpu.S)
1:  stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    GM      x19
    mov     x20, x1                     // pos
    mov     x21, x2                     // want_logits

    // x = embed[token]
    ldr     x9, [x19, #M_EMB]
    ldr     x10, [x19, #M_EMB_RS]
    madd    x0, x0, x10, x9
    ldr     x1, [x19, #M_X]
    ldr     x2, [x19, #M_DIM]
    bl      _dequant_row_q8_0
    // cos/sin for pos
    ldr     x0, [x19, #M_COS]
    ldr     x1, [x19, #M_SIN]
    ldr     x2, [x19, #M_INVF]
    ldr     x3, [x19, #M_HD]
    lsr     x3, x3, #1
    mov     x4, x20
    bl      _compute_rope_cs

    mov     x22, #0                     // layer
    ldr     x23, [x19, #M_LAYERS]       // layer base
Lfw_layer:
    ldr     x9, [x19, #M_NL]
    cmp     x22, x9
    b.hs    Lfw_final

    // ---- attention block ----
    ldr     x0, [x19, #M_XB]
    ldr     x1, [x19, #M_X]
    mov     x2, x23                     // input_layernorm at +0
    ldr     x3, [x19, #M_DIM]
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    QUANT   M_XB, M_DIM
    LMATMUL M_L_Q, M_Q, M_DIM, M_QDIM
    LMATMUL M_L_K, M_K, M_DIM, M_KVDIM
    LMATMUL M_L_V, M_V, M_DIM, M_KVDIM
    HEADNORM M_Q, M_NH, M_L_QN
    HEADNORM M_K, M_NKV, M_L_KN
    ldr     x0, [x19, #M_Q]
    ldr     x1, [x19, #M_COS]
    ldr     x2, [x19, #M_SIN]
    ldr     x3, [x19, #M_NH]
    ldr     x4, [x19, #M_HD]
    bl      _rope_apply
    ldr     x0, [x19, #M_K]
    ldr     x1, [x19, #M_COS]
    ldr     x2, [x19, #M_SIN]
    ldr     x3, [x19, #M_NKV]
    ldr     x4, [x19, #M_HD]
    bl      _rope_apply
    KVSTORE M_K, M_KC
    KVSTORE M_V, M_VC
    mov     x0, x22
    mov     x1, x20
    bl      _par_attn
    QUANT   M_ATT, M_QDIM
    LMATMUL M_L_O, M_XB2, M_QDIM, M_DIM
    ldr     x0, [x19, #M_X]
    ldr     x1, [x19, #M_XB2]
    ldr     x2, [x19, #M_DIM]
    bl      _vec_add

    // ---- MLP block ----
    ldr     x0, [x19, #M_XB]
    ldr     x1, [x19, #M_X]
    ldr     x9, [x19, #M_L_PN]
    add     x2, x23, x9
    ldr     x3, [x19, #M_DIM]
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    QUANT   M_XB, M_DIM
    LMATMUL M_L_G, M_HB, M_DIM, M_HID
    LMATMUL M_L_U, M_HB2, M_DIM, M_HID
    ldr     x0, [x19, #M_HB]
    ldr     x1, [x19, #M_HB2]
    ldr     x2, [x19, #M_HID]
    bl      _silu_mul
    QUANT   M_HB, M_HID
    LMATMUL M_L_D, M_XB2, M_HID, M_DIM
    ldr     x0, [x19, #M_X]
    ldr     x1, [x19, #M_XB2]
    ldr     x2, [x19, #M_DIM]
    bl      _vec_add

    ADDR    x9, _g_dump_layers_fd       // debug: x after each layer (--dump-layers)
    ldr     x0, [x9]
    cbz     x0, 1f
    ldr     x1, [x19, #M_X]
    ldr     x2, [x19, #M_DIM]
    lsl     x2, x2, #2
    bl      _write
1:  ldr     x9, [x19, #M_LSTRIDE]
    add     x23, x23, x9
    add     x22, x22, #1
    b       Lfw_layer

Lfw_final:
    cbz     x21, Lfw_ret
    ldr     x0, [x19, #M_X]
    ldr     x1, [x19, #M_X]
    ldr     x2, [x19, #M_FNORM]
    ldr     x3, [x19, #M_DIM]
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    QUANT   M_X, M_DIM
    ldr     x0, [x19, #M_EMB]
    ldr     x1, [x19, #M_LOGITS]
    ldr     x2, [x19, #M_DIM]
    ldr     x3, [x19, #M_VOCAB]
    bl      _par_matmul
Lfw_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// ----------------------------------------------------------------------------
// _attn_range(layer, pos, h0, h1): for each query head h in [h0, h1)
//   sc[t] = dot(q_h, K[l][h/g][t]) * scale, t = 0..pos ; softmax(sc, pos+1)
//   att_h = sum_t sc[t] * V[l][h/g][t]
// Score buffer per head (SCORES + h*ctx*4): heads can run on different threads.
// ----------------------------------------------------------------------------
FUNC(attn_range)
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    str     d8, [sp, #96]
    GM      x19
    mov     x20, x0                     // layer
    mov     x21, x1                     // pos
    mov     x22, x2                     // h
    mov     x23, x3                     // h1
    ldr     x28, [x19, #M_HD]
    ldr     s8, [x19, #M_SCALE]
Lat_head:
    cmp     x22, x23
    b.hs    Lat_ret
    // kv head and cache bases
    ldr     x9, [x19, #M_NH]
    ldr     x10, [x19, #M_NKV]
    udiv    x9, x9, x10                 // group
    udiv    x9, x22, x9                 // kv_h
    ldr     x10, [x19, #M_KV_HBYTES]
    mul     x9, x9, x10
    ldr     x10, [x19, #M_KV_LBYTES]
    madd    x25, x20, x10, x9           // offset of (layer, kv_h) in a cache
    ldr     x9, [x19, #M_Q]
    mul     x10, x22, x28
    add     x24, x9, x10, lsl #2        // q_h
    ldr     x9, [x19, #M_CTX]
    mul     x9, x22, x9
    ldr     x10, [x19, #M_SCORES]
    add     x26, x10, x9, lsl #2        // sc
    // scores
    ldr     x27, [x19, #M_KC]
    add     x27, x27, x25               // K row t = 0
    mov     x9, #0
    str     x9, [sp, #104]              // t
1:  ldr     x9, [sp, #104]
    cmp     x9, x21
    b.hi    2f
    mov     x0, x24
    mov     x1, x27
    mov     x2, x28
    bl      _dot_f32
    fmul    s0, s0, s8
    ldr     x9, [sp, #104]
    str     s0, [x26, x9, lsl #2]
    add     x9, x9, #1
    str     x9, [sp, #104]
    add     x27, x27, x28, lsl #2
    b       1b
2:  mov     x0, x26
    add     x1, x21, #1
    bl      _softmax
    // att_h = 0
    ldr     x9, [x19, #M_ATT]
    mul     x10, x22, x28
    add     x24, x9, x10, lsl #2        // att_h (q_h no longer needed)
    mov     x9, x24
    mov     x10, x28
    movi    v0.16b, #0
3:  st1     {v0.4s}, [x9], #16
    subs    x10, x10, #4
    b.ne    3b
    // weighted V
    ldr     x27, [x19, #M_VC]
    add     x27, x27, x25
    mov     x9, #0
    str     x9, [sp, #104]
4:  ldr     x9, [sp, #104]
    cmp     x9, x21
    b.hi    5f
    ldr     s0, [x26, x9, lsl #2]
    mov     x0, x24
    mov     x1, x27
    mov     x2, x28
    bl      _saxpy_f32
    ldr     x9, [sp, #104]
    add     x9, x9, #1
    str     x9, [sp, #104]
    add     x27, x27, x28, lsl #2
    b       4b
5:  add     x22, x22, #1
    b       Lat_head
Lat_ret:
    ldr     d8, [sp, #96]
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret

    .zerofill __DATA,__bss,_g_dump_layers_fd,8,3
    .globl _g_dump_layers_fd
