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
//   _transformer_forward_batch(const u32 *tokens, u64 pos0, u64 B, u64 want_logits)
//       CPU batched prefill of B <= CPU_PB tokens at pos0.. (default Q8 mode only)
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

// weight type of the next layer matmul group (x86 SET_WQ4): Q4 type if the
// group is in M_Q4G, else 0 = Q8_0. Set before every group so a Q4 type never
// leaks into a Q8_0 group (files exported with --q8-keep mix both).
.macro SETWT grp
    ldr     x9, [x19, #M_Q4G]
    ldr     x0, [x19, #M_Q4T]
    tst     x9, #\grp
    csel    x0, x0, xzr, ne
    bl      _matmul_set_wq4
.endm
// LM head: Q4_0 when the (tied) embedding is Q4_0, else Q8_0
.macro SETWT_HEAD
    ldr     x0, [x19, #M_Q4E]
    bl      _matmul_set_wq4
.endm
// embedding row x0 -> x1 (dim x2): Q8_0, or Q4_0 when M_Q4E
.macro EMBROW
    ldr     x9, [x19, #M_Q4E]
    cbz     x9, 91f
    bl      _dequant_row_q4_0
    b       92f
91: bl      _dequant_row_q8_0
92:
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
    cbz     x9, 2f
    b       _gpu_forward                // --gpu: Metal path (engine/forward_gpu.S; v3 -> forward35_gpu.S)
2:  GM      x9
    ldr     x9, [x9, #M_ARCH35]
    cbz     x9, 1f
    b       _fw35                       // .asmbin v3 Qwen3.5 (engine/forward35.S)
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
    EMBROW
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
    SETWT   Q4G_QKV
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
    SETWT   Q4G_O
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
    SETWT   Q4G_GU
    LMATMUL M_L_G, M_HB, M_DIM, M_HID
    LMATMUL M_L_U, M_HB2, M_DIM, M_HID
    ldr     x0, [x19, #M_HB]
    ldr     x1, [x19, #M_HB2]
    ldr     x2, [x19, #M_HID]
    bl      _silu_mul
    QUANT   M_HB, M_HID
    SETWT   Q4G_DOWN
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
    SETWT_HEAD
    ldr     x0, [x19, #M_HEAD]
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
// _transformer_forward_batch(tokens x0, pos0 x1, B x2, want_logits x3)
// Role of shared/transformer.asm transformer_forward_batch: the seven
// projections of a layer run once for all B tokens (_par_bmatmul: a weight row
// is streamed once, reused for every token); everything else (norms, QK-norm,
// RoPE, KV write, causal attention, residuals) runs token by token in order
// through the same routines as _transformer_forward, by pointing M_Q / M_K /
// M_V / M_ATT / M_COS / M_SIN at token b's rows. Every value is computed with
// the same operation sequence as the per-token path: bit-identical results.
// Rows: BX/BXB [B][dim], BQ/BATT [B][qdim], BK/BV [B][kvdim], BXB2 [B][dim],
// BHB/BHB2 [B][hidden], BCOS/BSIN [B][hd/2]; Q8 activations in _q8b_xq/_q8b_xs.
// want_logits: logits of the last token (its x is copied to M_X, then the
// per-token final norm + LM head run unchanged).
// ----------------------------------------------------------------------------
#define FB_POS0   96
#define FB_B      104
#define FB_SAVE   112       // saved M_Q, M_K, M_V, M_ATT, M_COS, M_SIN (48 B)
#define FB_I      160
#define FB_FRAME  176
#define Q8_MAX_K_FB 16384     // = Q8_MAX_K in kernels/matmul.S (batch slot stride)

// row address: dst = [x19 + field] + idx * [x19 + lenfield] * 4
.macro ROWP dst, field, idx, lenf
    ldr     \dst, [x19, #\lenf]
    mul     \dst, \dst, \idx
    ldr     x17, [x19, #\field]
    add     \dst, x17, \dst, lsl #2
.endm
// quantize row b (x26) of field (length lenf) into batch slot b
.macro BQUANT field, lenf
    ROWP    x0, \field, x26, \lenf
    ldr     x1, [x19, #\lenf]
    ADDR    x2, _q8b_xq
    mov     x9, #Q8_MAX_K_FB
    madd    x2, x26, x9, x2
    ADDR    x3, _q8b_xs
    mov     x9, #(Q8_MAX_K_FB / 32 * 4)
    madd    x3, x26, x9, x3
    bl      _quantize_x_q8_0_to
.endm
// batched projection: weights at layer offset wofs, output rows field (len outf)
.macro BMATMUL wofs, out, kf, rf
    ldr     x9, [x19, #\rf]
    lsl     x9, x9, #2
    ADDR    x10, _q8b_ostride
    str     x9, [x10]
    ldr     x9, [x19, #\wofs]
    add     x0, x23, x9
    ldr     x1, [x19, #\out]
    ldr     x2, [x19, #\kf]
    ldr     x3, [x19, #\rf]
    bl      _par_bmatmul
.endm
// for b (x26) = 0 .. B-1: body
.macro FOR_B lbl
    mov     x26, #0
\lbl:
.endm
.macro NEXT_B lbl
    add     x26, x26, #1
    ldr     x9, [sp, #FB_B]
    cmp     x26, x9
    b.lo    \lbl
.endm
FUNC(transformer_forward_batch)
    sub     sp, sp, #FB_FRAME
    stp     x29, x30, [sp]
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    GM      x19
    mov     x28, x0                     // tokens
    str     x1, [sp, #FB_POS0]
    str     x2, [sp, #FB_B]
    mov     x21, x3                     // want_logits
    ADDR    x9, _q8b_n
    str     x2, [x9]
    ldp     x9, x10, [x19, #M_Q]        // M_Q, M_K
    stp     x9, x10, [sp, #FB_SAVE]
    ldr     x9, [x19, #M_V]
    ldr     x10, [x19, #M_ATT]
    stp     x9, x10, [sp, #FB_SAVE + 16]
    ldr     x9, [x19, #M_COS]
    ldr     x10, [x19, #M_SIN]
    stp     x9, x10, [sp, #FB_SAVE + 32]

    // x[b] = embed[tok[b]] ; cos/sin rows for pos0 + b
    FOR_B   Lfb_emb
    ldr     w0, [x28, x26, lsl #2]
    ldr     x9, [x19, #M_EMB]
    ldr     x10, [x19, #M_EMB_RS]
    madd    x0, x0, x10, x9
    ROWP    x1, M_BX, x26, M_DIM
    ldr     x2, [x19, #M_DIM]
    EMBROW
    ldr     x9, [x19, #M_HD]
    lsr     x9, x9, #1
    mul     x9, x9, x26
    ldr     x0, [x19, #M_BCOS]
    add     x0, x0, x9, lsl #2
    ldr     x1, [x19, #M_BSIN]
    add     x1, x1, x9, lsl #2
    ldr     x2, [x19, #M_INVF]
    ldr     x3, [x19, #M_HD]
    lsr     x3, x3, #1
    ldr     x4, [sp, #FB_POS0]
    add     x4, x4, x26
    bl      _compute_rope_cs
    NEXT_B  Lfb_emb

    mov     x22, #0                     // layer
    ldr     x23, [x19, #M_LAYERS]
Lfb_layer:
    ldr     x9, [x19, #M_NL]
    cmp     x22, x9
    b.hs    Lfb_final

    // ---- attention: norm + quantize every token, batched Q/K/V ----
    FOR_B   Lfb_n1
    ROWP    x0, M_BXB, x26, M_DIM
    ROWP    x1, M_BX, x26, M_DIM
    mov     x2, x23
    ldr     x3, [x19, #M_DIM]
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    BQUANT  M_BXB, M_DIM
    NEXT_B  Lfb_n1
    BMATMUL M_L_Q, M_BQ, M_DIM, M_QDIM
    BMATMUL M_L_K, M_BK, M_DIM, M_KVDIM
    BMATMUL M_L_V, M_BV, M_DIM, M_KVDIM

    // ---- per token, in order: QK-norm, RoPE, KV write, causal attention ----
    mov     x9, #0
    str     x9, [sp, #FB_I]
Lfb_tok:
    ldr     x26, [sp, #FB_I]
    ROWP    x9, M_BQ, x26, M_QDIM
    str     x9, [x19, #M_Q]
    ROWP    x9, M_BATT, x26, M_QDIM
    str     x9, [x19, #M_ATT]
    ROWP    x9, M_BK, x26, M_KVDIM
    str     x9, [x19, #M_K]
    ROWP    x9, M_BV, x26, M_KVDIM
    str     x9, [x19, #M_V]
    ldr     x9, [x19, #M_HD]
    lsr     x9, x9, #1
    mul     x9, x9, x26
    ldr     x10, [x19, #M_BCOS]
    add     x10, x10, x9, lsl #2
    str     x10, [x19, #M_COS]
    ldr     x10, [x19, #M_BSIN]
    add     x10, x10, x9, lsl #2
    str     x10, [x19, #M_SIN]
    ldr     x20, [sp, #FB_POS0]
    add     x20, x20, x26               // pos of token b (KVSTORE / par_attn)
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
    ldr     x26, [sp, #FB_I]
    BQUANT  M_BATT, M_QDIM
    ldr     x26, [sp, #FB_I]
    add     x26, x26, #1
    str     x26, [sp, #FB_I]
    ldr     x9, [sp, #FB_B]
    cmp     x26, x9
    b.lo    Lfb_tok

    // ---- output projection + residual ----
    BMATMUL M_L_O, M_BXB2, M_QDIM, M_DIM
    FOR_B   Lfb_r1
    ROWP    x0, M_BX, x26, M_DIM
    ROWP    x1, M_BXB2, x26, M_DIM
    ldr     x2, [x19, #M_DIM]
    bl      _vec_add
    NEXT_B  Lfb_r1

    // ---- MLP ----
    FOR_B   Lfb_n2
    ROWP    x0, M_BXB, x26, M_DIM
    ROWP    x1, M_BX, x26, M_DIM
    ldr     x9, [x19, #M_L_PN]
    add     x2, x23, x9
    ldr     x3, [x19, #M_DIM]
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    BQUANT  M_BXB, M_DIM
    NEXT_B  Lfb_n2
    BMATMUL M_L_G, M_BHB, M_DIM, M_HID
    BMATMUL M_L_U, M_BHB2, M_DIM, M_HID
    FOR_B   Lfb_act
    ROWP    x0, M_BHB, x26, M_HID
    ROWP    x1, M_BHB2, x26, M_HID
    ldr     x2, [x19, #M_HID]
    bl      _silu_mul
    BQUANT  M_BHB, M_HID
    NEXT_B  Lfb_act
    BMATMUL M_L_D, M_BXB2, M_HID, M_DIM
    FOR_B   Lfb_r2
    ROWP    x0, M_BX, x26, M_DIM
    ROWP    x1, M_BXB2, x26, M_DIM
    ldr     x2, [x19, #M_DIM]
    bl      _vec_add
    NEXT_B  Lfb_r2

    ldr     x9, [x19, #M_LSTRIDE]
    add     x23, x23, x9
    add     x22, x22, #1
    b       Lfb_layer

Lfb_final:
    // restore the per-token buffers
    ldp     x9, x10, [sp, #FB_SAVE]
    stp     x9, x10, [x19, #M_Q]
    ldp     x9, x10, [sp, #FB_SAVE + 16]
    str     x9, [x19, #M_V]
    str     x10, [x19, #M_ATT]
    ldp     x9, x10, [sp, #FB_SAVE + 32]
    str     x9, [x19, #M_COS]
    str     x10, [x19, #M_SIN]
    // x of the last token -> M_X (also what --dump-hidden reads)
    ldr     x26, [sp, #FB_B]
    sub     x26, x26, #1
    ROWP    x1, M_BX, x26, M_DIM
    ldr     x0, [x19, #M_X]
    ldr     x2, [x19, #M_DIM]
1:  ldr     q0, [x1], #16
    str     q0, [x0], #16
    subs    x2, x2, #4
    b.ne    1b
    cbz     x21, Lfb_ret
    ldr     x0, [x19, #M_X]
    ldr     x1, [x19, #M_X]
    ldr     x2, [x19, #M_FNORM]
    ldr     x3, [x19, #M_DIM]
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    QUANT   M_X, M_DIM
    SETWT_HEAD
    ldr     x0, [x19, #M_HEAD]
    ldr     x1, [x19, #M_LOGITS]
    ldr     x2, [x19, #M_DIM]
    ldr     x3, [x19, #M_VOCAB]
    bl      _par_matmul
Lfb_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp]
    add     sp, sp, #FB_FRAME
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
