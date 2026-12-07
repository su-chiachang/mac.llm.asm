// ============================================================================
// forward35.S — Qwen3.5 decoder forward pass for one token (.asmbin v3; port
// of the QWEN35 path of shared/transformer.asm, same operation order as there
// and as scripts/qwen35/ref_numpy.py):
//   x = embed[tok]; at pos 0 every DeltaNet state and conv history is zeroed
//   per layer (descriptor table, model35.S):
//     h = rmsnorm(x, in_norm)                       (norm weights carry 1+w)
//     type 0, full attention: [q|k|v|gate] = W_proj h; per-head rmsnorm of q, k;
//        RoPE on the first rot_dim dims of every head; KV cache (index = the
//        full-attention ordinal); att = GQA softmax(q.K / sqrt(hd)) V;
//        att *= sigmoid(gate); x += W_out att
//     type 1, Gated DeltaNet: [qkv|z] = W_proj h; a = W_a h, b = W_b h (f32);
//        qkv = silu(conv4(qkv)); per head: q = l2norm(q) / sqrt(128),
//        k = l2norm(k), g = -exp(A) * softplus(a + dt_bias), beta = sigmoid(b),
//        recurrence (kernels/deltanet.S), o = rmsnorm(o) * w (plain w);
//        x += W_out (silu(z) * o)
//     h = rmsnorm(x, post_norm); x += W_down (silu(W_gate h) * W_up h)
//   logits = embed^T rmsnorm(x, final_norm)        (tied head)
//
//   _fw35(u64 token, u64 pos, u64 want_logits)   (from _transformer_forward)
//   _dn_heads_range(u64 h0, u64 h1)              DeltaNet heads (thread job)
// Descriptor slots: 0 in_norm 1 post_norm 2 W_proj 3 W_out 4 W_gateup 5 W_down;
// type 0: 6 q_norm 7 k_norm; type 1: 6 conv_w [4][convd] 7 negExpA 8 dt_bias
// 9 gnorm_w 10 W_b 11 W_a.
// ============================================================================

#include "engine.h"

#define DESC_BYTES 136

    .text

// reg = absolute address of descriptor slot i of the current layer (x23)
.macro SLOT reg, i
    ldr     \reg, [x23, #(8 + 8 * \i)]
    add     \reg, x28, \reg
.endm

.macro QUANT35 buf, kf
    ldr     x0, [x19, #\buf]
    ldr     x1, [x19, #\kf]
    bl      _quantize_x_q8_0
.endm

// out field = W(slot) x (activations quantized by QUANT35): K field, rows reg
.macro MATMUL35 slot, out, kf, rows
    SLOT    x0, \slot
    ldr     x1, [x19, #\out]
    ldr     x2, [x19, #\kf]
    mov     x3, \rows
    bl      _par_matmul
.endm

.macro RESID
    ldr     x0, [x19, #M_X]
    ldr     x1, [x19, #M_XB2]
    ldr     x2, [x19, #M_DIM]
    bl      _vec_add
.endm

// per-head rmsnorm in place over cnt heads of head_dim: base field, count field, slot
.macro HEADNORM35 buf, cntf, slot
    ldr     x24, [x19, #\buf]
    ldr     x25, [x19, #\cntf]
    SLOT    x26, \slot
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

// RoPE on the first rot_dim dims of each of cnt heads (stride head_dim)
.macro ROPE35 buf, cntf
    ldr     x24, [x19, #\buf]
    ldr     x25, [x19, #\cntf]
1:  mov     x0, x24
    ldr     x1, [x19, #M_COS]
    ldr     x2, [x19, #M_SIN]
    mov     x3, #1
    ldr     x4, [x19, #M_ROT]
    bl      _rope_apply
    ldr     x9, [x19, #M_HD]
    add     x24, x24, x9, lsl #2
    subs    x25, x25, #1
    b.ne    1b
.endm

// copy this token's kv heads into the cache at (ordinal x26, pos x20)
.macro KVSTORE35 src, cache
    ldr     x9, [x19, #\cache]
    ldr     x10, [x19, #M_KV_LBYTES]
    madd    x9, x26, x10, x9
    ldr     x10, [x19, #M_HD]
    lsl     x10, x10, #2
    madd    x9, x20, x10, x9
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

// frame: 16..95 callee saves, 96 full ordinal, 104 DeltaNet ordinal, 112 token
#define F_FULL  96
#define F_LIN   104
#define F_TOK   112
#define F_SIZE  128

FUNC(fw35)
    sub     sp, sp, #F_SIZE
    stp     x29, x30, [sp]
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    GM      x19
    mov     x20, x1                     // pos
    mov     x21, x2                     // want_logits
    str     x0, [sp, #F_TOK]
    str     xzr, [sp, #F_FULL]
    str     xzr, [sp, #F_LIN]
    ldr     x28, [x19, #M_MM]
    // start of a sequence: zero the DeltaNet states and conv histories
    cbnz    x20, 1f
    ldr     x0, [x19, #M_DNS]
    ldr     x1, [x19, #M_DNZ]
    bl      _bzero
1:  // x = embed[token]
    ldr     x0, [sp, #F_TOK]
    ldr     x9, [x19, #M_EMB]
    ldr     x10, [x19, #M_EMB_RS]
    madd    x0, x0, x10, x9
    ldr     x1, [x19, #M_X]
    ldr     x2, [x19, #M_DIM]
    bl      _dequant_row_q8_0
    // cos / sin of the rotary part for pos
    ldr     x0, [x19, #M_COS]
    ldr     x1, [x19, #M_SIN]
    ldr     x2, [x19, #M_INVF]
    ldr     x3, [x19, #M_ROT]
    lsr     x3, x3, #1
    mov     x4, x20
    bl      _compute_rope_cs

    mov     x22, #0                     // layer
Lf35_layer:
    ldr     x9, [x19, #M_NL]
    cmp     x22, x9
    b.hs    Lf35_final
    ldr     x23, [x19, #M_LTAB]
    mov     x9, #DESC_BYTES
    madd    x23, x22, x9, x23           // descriptor

    ldr     x0, [x19, #M_XB]
    ldr     x1, [x19, #M_X]
    SLOT    x2, 0
    ldr     x3, [x19, #M_DIM]
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    ldr     w9, [x23]
    cbnz    w9, Lf35_dn

    // ---- full attention (gated) ----
    QUANT35 M_XB, M_DIM
    ldr     x27, [x19, #M_QDIM]
    ldr     x9, [x19, #M_KVDIM]
    add     x27, x27, x9, lsl #1
    ldr     x9, [x19, #M_GATE]
    add     x27, x27, x9                // rows q | k | v | gate
    MATMUL35 2, M_P, M_DIM, x27
    HEADNORM35 M_Q, M_NH, 6
    HEADNORM35 M_K, M_NKV, 7
    ROPE35  M_Q, M_NH
    ROPE35  M_K, M_NKV
    ldr     x26, [sp, #F_FULL]
    KVSTORE35 M_K, M_KC
    KVSTORE35 M_V, M_VC
    mov     x0, x26
    mov     x1, x20
    bl      _par_attn
    add     x26, x26, #1
    str     x26, [sp, #F_FULL]
    ldr     x9, [x19, #M_GATE]          // att *= sigmoid(gate), before W_out
    cbz     x9, 1f
    ldr     x0, [x19, #M_ATT]
    ldr     x1, [x19, #M_V]
    ldr     x10, [x19, #M_KVDIM]
    add     x1, x1, x10, lsl #2
    ldr     x2, [x19, #M_QDIM]
    bl      _sigmoid_mul
1:  QUANT35 M_ATT, M_QDIM
    ldr     x27, [x19, #M_DIM]
    MATMUL35 3, M_XB2, M_QDIM, x27
    RESID
    b       Lf35_mlp

    // ---- Gated DeltaNet ----
Lf35_dn:
    QUANT35 M_XB, M_DIM
    ldr     x27, [x19, #M_CONVD]
    ldr     x9, [x19, #M_VALD]
    add     x27, x27, x9                // rows qkv | z
    MATMUL35 2, M_P, M_DIM, x27
    // a[h] = W_a[h] . h, b[h] = W_b[h] . h   (f32 weights, f32 input)
    SLOT    x24, 11
    SLOT    x25, 10
    mov     x26, #0
2:  ldr     x9, [x19, #M_LINH]
    cmp     x26, x9
    b.hs    3f
    mov     x0, x24
    ldr     x1, [x19, #M_XB]
    ldr     x2, [x19, #M_DIM]
    bl      _dot_f32
    ldr     x9, [x19, #M_AB]
    str     s0, [x9, x26, lsl #2]
    mov     x0, x25
    ldr     x1, [x19, #M_XB]
    ldr     x2, [x19, #M_DIM]
    bl      _dot_f32
    ldr     x9, [x19, #M_AB]
    add     x9, x9, #128
    str     s0, [x9, x26, lsl #2]
    ldr     x9, [x19, #M_DIM]
    add     x24, x24, x9, lsl #2
    add     x25, x25, x9, lsl #2
    add     x26, x26, #1
    b       2b
3:  // causal conv (kernel 4) over the conv channels, then SiLU
    ldr     x26, [sp, #F_LIN]
    ldr     x0, [x19, #M_P]
    ldr     x9, [x19, #M_CONVD]
    mov     x10, #12
    mul     x9, x9, x10
    ldr     x1, [x19, #M_DNC]
    madd    x1, x26, x9, x1             // + ordinal * 3 rows * convd * 4
    SLOT    x2, 6
    ldr     x3, [x19, #M_CONVD]
    bl      _conv4_step
    ldr     x0, [x19, #M_P]
    ldr     x1, [x19, #M_ONES]
    ldr     x2, [x19, #M_CONVD]
    bl      _silu_mul
    // heads (threads): -> M_ATT [H][128]
    ADDR    x9, Ldnjob
    str     x26, [x9]
    SLOT    x10, 7
    str     x10, [x9, #8]
    SLOT    x10, 8
    str     x10, [x9, #16]
    SLOT    x10, 9
    str     x10, [x9, #24]
    bl      _par_dn
    add     x26, x26, #1
    str     x26, [sp, #F_LIN]
    // z = silu(z) * o ; x += W_out z
    ldr     x24, [x19, #M_P]
    ldr     x9, [x19, #M_CONVD]
    add     x24, x24, x9, lsl #2        // z
    mov     x0, x24
    ldr     x1, [x19, #M_ATT]
    ldr     x2, [x19, #M_VALD]
    bl      _silu_mul
    mov     x0, x24
    ldr     x1, [x19, #M_VALD]
    bl      _quantize_x_q8_0
    ldr     x27, [x19, #M_DIM]
    MATMUL35 3, M_XB2, M_VALD, x27
    RESID

    // ---- MLP ----
Lf35_mlp:
    ldr     x0, [x19, #M_XB]
    ldr     x1, [x19, #M_X]
    SLOT    x2, 1
    ldr     x3, [x19, #M_DIM]
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    QUANT35 M_XB, M_DIM
    ldr     x27, [x19, #M_HID]
    lsl     x27, x27, #1                // rows gate | up
    MATMUL35 4, M_P, M_DIM, x27
    ldr     x0, [x19, #M_HB]
    ldr     x1, [x19, #M_HB2]
    ldr     x2, [x19, #M_HID]
    bl      _silu_mul
    QUANT35 M_HB, M_HID
    ldr     x27, [x19, #M_DIM]
    MATMUL35 5, M_XB2, M_HID, x27
    RESID

    ADDR    x9, _g_dump_layers_fd       // debug: x after each layer (--dump-layers)
    ldr     x0, [x9]
    cbz     x0, 1f
    ldr     x1, [x19, #M_X]
    ldr     x2, [x19, #M_DIM]
    lsl     x2, x2, #2
    bl      _write
1:  add     x22, x22, #1
    b       Lf35_layer

Lf35_final:
    cbz     x21, Lf35_ret
    ldr     x0, [x19, #M_X]
    ldr     x1, [x19, #M_X]
    ldr     x2, [x19, #M_FNORM]
    ldr     x3, [x19, #M_DIM]
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    QUANT35 M_X, M_DIM
    ldr     x0, [x19, #M_HEAD]
    ldr     x1, [x19, #M_LOGITS]
    ldr     x2, [x19, #M_DIM]
    ldr     x3, [x19, #M_VOCAB]
    bl      _par_matmul
Lf35_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp]
    add     sp, sp, #F_SIZE
    ret

// ----------------------------------------------------------------------------
// _dn_heads_range(h0, h1): DeltaNet heads h0..h1-1 of the current layer (job in
// Ldnjob: ordinal, negExpA, dt_bias, gnorm_w). In M_P: q [H][128] | k | v;
// out: M_ATT[h*128..] = rmsnorm(o_h) * gnorm_w. softplus, the decay and beta
// in f64 (as shared/transformer.asm deltanet_heads_range).
// ----------------------------------------------------------------------------
#define D_DEC   80
#define D_BETA  84
#define D_SIZE  96
FUNC(dn_heads_range)
    sub     sp, sp, #D_SIZE
    stp     x29, x30, [sp]
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    GM      x19
    ADDR    x26, Ldnjob
    mov     x20, x0                     // h
    mov     x21, x1                     // h1
1:  cmp     x20, x21
    b.hs    9f
    ldr     x22, [x19, #M_P]
    add     x22, x22, x20, lsl #9       // q_h
    ldr     x9, [x19, #M_VALD]
    add     x23, x22, x9, lsl #2        // k_h
    add     x24, x23, x9, lsl #2        // v_h
    mov     x0, x22
    mov     x1, #128
    bl      _l2norm
    mov     x0, x22
    mov     x1, #128
    ldr     s0, [x19, #M_DNQS]
    bl      _scale_f32
    mov     x0, x23
    mov     x1, #128
    bl      _l2norm
    // sp = a + dt_bias ; softplus = sp > 20 ? sp : log(1 + exp(sp))
    ldr     x9, [x19, #M_AB]
    ldr     s0, [x9, x20, lsl #2]
    fcvt    d0, s0
    ldr     x9, [x26, #16]
    ldr     s1, [x9, x20, lsl #2]
    fcvt    d1, s1
    fadd    d0, d0, d1
    fmov    d1, #20.0
    fcmp    d0, d1
    b.gt    2f
    bl      _exp_f64
    fmov    d1, #1.0
    fadd    d0, d0, d1
    bl      _log_f64
2:  ldr     x9, [x26, #8]
    ldr     s1, [x9, x20, lsl #2]
    fcvt    d1, s1                      // negExpA = -exp(A_log)
    fmul    d0, d0, d1                  // g
    bl      _exp_f64
    fcvt    s0, d0
    str     s0, [sp, #D_DEC]            // dec = exp(g)
    ldr     x9, [x19, #M_AB]
    add     x9, x9, #128
    ldr     s0, [x9, x20, lsl #2]
    fcvt    d0, s0
    fneg    d0, d0
    bl      _exp_f64                    // exp(-b)
    fmov    d1, #1.0
    fadd    d0, d0, d1
    fdiv    d0, d1, d0
    fcvt    s0, d0
    str     s0, [sp, #D_BETA]           // beta = sigmoid(b)
    // S of (ordinal, h): (ord * H + h) * 64 KiB
    ldr     x9, [x26]
    ldr     x10, [x19, #M_LINH]
    madd    x9, x9, x10, x20
    ldr     x0, [x19, #M_DNS]
    add     x0, x0, x9, lsl #16
    mov     x1, x22
    mov     x2, x23
    mov     x3, x24
    ldr     x25, [x19, #M_ATT]
    add     x25, x25, x20, lsl #9       // o_h
    mov     x4, x25
    ldr     s0, [sp, #D_DEC]
    ldr     s1, [sp, #D_BETA]
    bl      _deltanet_head
    // gated norm, part 1: o = rmsnorm(o) * w (silu(z) after the join)
    mov     x0, x25
    mov     x1, x25
    ldr     x2, [x26, #24]
    mov     x3, #128
    ldr     s0, [x19, #M_EPS]
    bl      _rmsnorm
    add     x20, x20, #1
    b       1b
9:  ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp]
    add     sp, sp, #D_SIZE
    ret

    .zerofill __DATA,__bss,Ldnjob,32,3
