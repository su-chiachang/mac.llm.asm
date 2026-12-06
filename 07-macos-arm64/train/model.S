// ============================================================================
// model.S — AArch64 / Mach-O port of 03-minigpt-train/model.asm
//   Mini-GPT model layout, init, forward, backward, AdamW step and
//   autoregressive sampling. Mechanical label-by-label translation; see the
//   conventions in train.h (rdi x0, rsi x1, rdx x2, rcx x3, r8 x4, r9 x5,
//   rax x9, r10 x10, r11 x11, rbx x19, rbp x20, r12..r15 x21..x24).
//
// Architecture (FP32, modern Llama/GPT style):
//   - Token Embedding [V, D]
//   - L Transformer Layers:
//       RMSNorm -> Q/K/V -> Split-Half RoPE -> Causal MHA -> O-proj + Residual
//       RMSNorm -> SwiGLU (gate/up/down) + Residual
//   - Final RMSNorm -> Untied LM Head [V, D] -> Cross-Entropy Loss
//
// Contiguous flat parameter array order:
//   [tok_emb (V*D)]
//   for l in 0..L-1:
//     [ln1 (D), wq (D*D), wk (D*D), wv (D*D), wo (D*D),
//      ln2 (D), wgate (FF*D), wup (FF*D), wdown (D*FF)]
//   [final_ln (D)]
//   [lm_head (V*D)]
//
// Stack frames: x86 `push` (8 B) becomes PUSH (16 B slot) and every
// `sub rsp, N` is rounded up to a multiple of 16 so sp stays 16-byte aligned.
// Local offsets [rsp + k] keep their x86 values ([sp + k]); outgoing stack
// arguments still go to [sp + 0], [sp + 8], ... (the callee finds them at
// [sp + 16 + ...] after the 16-byte CALL return slot).
// ============================================================================

#include "train.h"

// ---- local helper macros (unique MDL_ prefix) ----
.macro MDL_ALIGN64 r                    // ALIGN64
    add     \r, \r, #63
    and     \r, \r, #-64
.endm
.macro MDL_ALLOC off, reg               // ALLOC_LOFF / ALLOC_ABUF (rbp = x20)
    MDL_ALIGN64 x20
    str     x20, [x19, #\off]
    add     x20, x20, \reg
.endm
.macro MDL_ACT dst, base, off           // mov dst, base ; add dst, [rbx + off]
    ldr     x12, [x19, #\off]
    add     \dst, \base, x12
.endm
.macro MDL_WPTR dst, base, loff         // mov dst,[rbx+loff] ; shl dst,2 ; add dst, base
    ldr     \dst, [x19, #\loff]
    lsl     \dst, \dst, #2
    add     \dst, \dst, \base
.endm
.macro MDL_REP_MOVSD                    // rep movsd: x3 dwords from x1 to x0 (uses x12)
    cbz     x3, Lmde\@
Lmdl\@:
    ldr     w12, [x1], #4
    str     w12, [x0], #4
    subs    x3, x3, #1
    b.ne    Lmdl\@
Lmde\@:
.endm

    .text
    .p2align 2

.globl g_trn
.globl gpt_init_layout
.globl gpt_init_weights
.globl gpt_free
.globl gpt_forward
.globl gpt_backward
.globl gpt_adamw_step
.globl gpt_sample

// ============================================================================
// int64 gpt_init_layout(void)
// Uses g_trn.{VOCAB, DIM, LAYERS, HEADS, HIDDEN, SEQ, BATCH, SAMPLE_ONLY}
// Computes parameter offsets, allocates parameter & activation arenas,
// precomputes RoPE cos/sin tables. Returns 0 on success, <0 on error (x9).
// ============================================================================
gpt_init_layout:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #32                 // DEVIATION: x86 sub rsp, 24 rounded up to keep sp 16-byte aligned

    ADRG    x19, g_trn

    // head_dim = dim / heads
    ldr     x9, [x19, #TRN_DIM]
    ldr     x12, [x19, #TRN_HEADS]
    udiv    x9, x9, x12                 // (x86 remainder in rdx is dead)
    str     x9, [x19, #TRN_HEAD_DIM]

    // att_scale = 1.0f / sqrt(head_dim)
    scvtf   s0, x9
    fsqrt   s0, s0
    ADRG    x14, mf_one
    ldr     s1, [x14]
    fdiv    s1, s1, s0
    str     s1, [x19, #TRN_ATT_SCALE]

    // BT = B * T
    ldr     x9, [x19, #TRN_BATCH]
    ldr     x12, [x19, #TRN_SEQ]
    mul     x9, x9, x12
    str     x9, [x19, #TRN_BT]

    // Compute parameter sub-offsets (in FLOAT counts)
    ldr     x21, [x19, #TRN_DIM]        // D
    ldr     x22, [x19, #TRN_HIDDEN]     // FF
    mul     x23, x21, x21               // D*D
    mul     x24, x21, x22               // D*FF

    // Within a single layer:
    str     xzr, [x19, #TRN_LOFF_LN1]
    mov     x9, x21                     // D
    str     x9, [x19, #TRN_LOFF_WQ]
    add     x9, x9, x23
    str     x9, [x19, #TRN_LOFF_WK]
    add     x9, x9, x23
    str     x9, [x19, #TRN_LOFF_WV]
    add     x9, x9, x23
    str     x9, [x19, #TRN_LOFF_WO]
    add     x9, x9, x23
    str     x9, [x19, #TRN_LOFF_LN2]
    add     x9, x9, x21
    str     x9, [x19, #TRN_LOFF_WGATE]
    add     x9, x9, x24
    str     x9, [x19, #TRN_LOFF_WUP]
    add     x9, x9, x24
    str     x9, [x19, #TRN_LOFF_WDOWN]
    add     x9, x9, x24
    str     x9, [x19, #TRN_LAYER_PARAMS] // 2*D + 4*D*D + 3*D*FF

    // Global parameter offsets:
    ldr     x3, [x19, #TRN_VOCAB]
    mul     x3, x3, x21                 // V * D
    str     x3, [x19, #TRN_POFF_LAYERS]

    ldr     x12, [x19, #TRN_LAYERS]
    mul     x9, x9, x12                 // L * layer_params
    add     x9, x9, x3                  // V*D + L*layer_params
    str     x9, [x19, #TRN_POFF_FINAL_LN]
    add     x9, x9, x21                 // + D
    str     x9, [x19, #TRN_POFF_LM_HEAD]
    add     x9, x9, x3                  // + V*D
    str     x9, [x19, #TRN_N_PARAMS]

    // Allocate parameter arena:
    //   Train mode: params, grads, opt_m, opt_v (4 * aligned(n_params * 4))
    //   Sample-only mode: params only (1 * aligned(n_params * 4))
    lsl     x9, x9, #2                  // n_params * 4
    MDL_ALIGN64 x9
    mov     x23, x9                     // single param block size
    ldr     x12, [x19, #TRN_SAMPLE_ONLY]
    cbnz    x12, Lgpt_init_layout_param_sample_only
    lsl     x9, x9, #2                  // * 4
Lgpt_init_layout_param_sample_only:
    str     x9, [x19, #TRN_PARAM_ARENA_SZ]
    mov     x0, x9
    CALL    sys_mmap_anon
    tbnz    x9, #63, Lgpt_init_layout_err
    str     x9, [x19, #TRN_PARAM_ARENA]
    str     x9, [x19, #TRN_PARAMS]
    ldr     x12, [x19, #TRN_SAMPLE_ONLY]
    cbnz    x12, Lgpt_init_layout_param_done
    add     x9, x9, x23
    str     x9, [x19, #TRN_GRADS]
    add     x9, x9, x23
    str     x9, [x19, #TRN_OPT_M]
    add     x9, x9, x23
    str     x9, [x19, #TRN_OPT_V]
Lgpt_init_layout_param_done:

    // Initialize AdamW FP64 powers b1_pow = 1.0, b2_pow = 1.0
    ADRG    x14, md_one
    ldr     d0, [x14]
    str     d0, [x19, #TRN_B1_POW]
    str     d0, [x19, #TRN_B2_POW]

    // ------------------------------------------------------------------------
    // Compute per-layer activation block offsets (inside LACT)
    // ------------------------------------------------------------------------
    ldr     x4, [x19, #TRN_BT]          // BT
    mul     x5, x4, x21
    lsl     x5, x5, #2                  // BT * D * 4
    mul     x10, x4, x22
    lsl     x10, x10, #2                // BT * FF * 4
    lsl     x11, x4, #2                 // BT * 4

    mov     x20, #0
    MDL_ALLOC TRN_OFF_LN1_OUT, x5
    MDL_ALLOC TRN_OFF_LN1_INV, x11
    MDL_ALLOC TRN_OFF_Q,       x5
    MDL_ALLOC TRN_OFF_K,       x5
    MDL_ALLOC TRN_OFF_V,       x5

    // Probs: B * H * T * T * 4
    ldr     x9, [x19, #TRN_BATCH]
    ldr     x12, [x19, #TRN_HEADS]
    mul     x9, x9, x12
    ldr     x12, [x19, #TRN_SEQ]
    mul     x9, x9, x12
    mul     x9, x9, x12
    lsl     x9, x9, #2
    MDL_ALLOC TRN_OFF_PROBS,   x9

    MDL_ALLOC TRN_OFF_ATT_OUT, x5
    MDL_ALLOC TRN_OFF_X_MID,   x5
    MDL_ALLOC TRN_OFF_LN2_OUT, x5
    MDL_ALLOC TRN_OFF_LN2_INV, x11
    MDL_ALLOC TRN_OFF_GATE,    x10
    MDL_ALLOC TRN_OFF_UP,      x10
    MDL_ALLOC TRN_OFF_ACT,     x10
    MDL_ALIGN64 x20
    str     x20, [x19, #TRN_LACT_STRIDE]

    // ------------------------------------------------------------------------
    // Compute global activation & scratch arena layout
    // ------------------------------------------------------------------------
    mov     x20, #0

    // layer_x: (L + 1) * BT * D * 4
    ldr     x9, [x19, #TRN_LAYERS]
    add     x9, x9, #1
    mul     x9, x9, x5
    MDL_ALLOC TRN_BUF_LAYER_X, x9

    // LACT: L * lact_stride
    ldr     x9, [x19, #TRN_LAYERS]
    ldr     x12, [x19, #TRN_LACT_STRIDE]
    mul     x9, x9, x12
    MDL_ALLOC TRN_BUF_LACT, x9

    MDL_ALLOC TRN_BUF_FINAL_OUT, x5
    MDL_ALLOC TRN_BUF_FINAL_INV, x11

    // logits: BT * V * 4
    ldr     x12, [x19, #TRN_VOCAB]
    mul     x9, x4, x12
    lsl     x9, x9, #2
    MDL_ALLOC TRN_BUF_LOGITS, x9
    MDL_ALLOC TRN_BUF_LOSSES, x11

    // buf_wt: max(D*D, D*FF, V*D) * 4 for W^T transpose
    mul     x9, x21, x21                // D*D
    mul     x3, x21, x22                // D*FF
    cmp     x3, x9
    b.ls    Lgpt_init_layout_wt1
    mov     x9, x3
Lgpt_init_layout_wt1:
    ldr     x3, [x19, #TRN_VOCAB]
    mul     x3, x3, x21                 // V*D
    cmp     x3, x9
    b.ls    Lgpt_init_layout_wt2
    mov     x9, x3
Lgpt_init_layout_wt2:
    lsl     x9, x9, #2
    MDL_ALLOC TRN_BUF_WT, x9

    // Backward scratch buffers (BUF_DTMP also used for o_out / down_out in forward)
    MDL_ALLOC TRN_BUF_DX,    x5
    MDL_ALLOC TRN_BUF_DTMP,  x5
    MDL_ALLOC TRN_BUF_DQ,    x5
    MDL_ALLOC TRN_BUF_DK,    x5
    MDL_ALLOC TRN_BUF_DV,    x5
    MDL_ALLOC TRN_BUF_DGATE, x10
    MDL_ALLOC TRN_BUF_DUP,   x10
    MDL_ALLOC TRN_BUF_DACT,  x10

    // RoPE buffers: inv_freq [hd/2 * 8], cos [T * hd/2 * 4], sin [T * hd/2 * 4]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    lsl     x9, x9, #2                  // (hd/2) * 8
    MDL_ALLOC TRN_BUF_INV_FREQ, x9
    ldr     x9, [x19, #TRN_HEAD_DIM]
    lsr     x9, x9, #1
    ldr     x12, [x19, #TRN_SEQ]
    mul     x9, x9, x12
    lsl     x9, x9, #2                  // T * (hd/2) * 4
    MDL_ALLOC TRN_BUF_ROPE_COS, x9
    MDL_ALLOC TRN_BUF_ROPE_SIN, x9

    // Batch x/y & sampling probs
    MDL_ALLOC TRN_BUF_BATCH_X, x11
    MDL_ALLOC TRN_BUF_BATCH_Y, x11
    ldr     x9, [x19, #TRN_VOCAB]
    lsl     x9, x9, #2
    MDL_ALLOC TRN_BUF_SAMPLE_P, x9

    MDL_ALIGN64 x20
    str     x20, [x19, #TRN_ACT_ARENA_SZ]

    mov     x0, x20
    CALL    sys_mmap_anon
    tbnz    x9, #63, Lgpt_init_layout_err
    str     x9, [x19, #TRN_ACT_ARENA]

    // Relocate all activation buffer offsets -> absolute pointers:
    //   BUF_LAYER_X (224), BUF_LACT (232)
    //   BUF_FINAL_OUT (352) .. BUF_SAMPLE_P (496) -> 19 pointers
    ldr     x12, [x19, #TRN_BUF_LAYER_X]
    add     x12, x12, x9
    str     x12, [x19, #TRN_BUF_LAYER_X]
    ldr     x12, [x19, #TRN_BUF_LACT]
    add     x12, x12, x9
    str     x12, [x19, #TRN_BUF_LACT]
    add     x3, x19, #TRN_BUF_FINAL_OUT
    mov     w2, #19
Lgpt_init_layout_reloc_lp:
    ldr     x12, [x3]
    add     x12, x12, x9
    str     x12, [x3]
    add     x3, x3, #8
    subs    w2, w2, #1
    b.ne    Lgpt_init_layout_reloc_lp

    // Precompute RoPE inv_freq and cos/sin tables for t = 0 .. T-1
    ldr     x0, [x19, #TRN_BUF_INV_FREQ]
    ldr     x1, [x19, #TRN_HEAD_DIM]
    ldr     s0, [x19, #TRN_ROPE_THETA]
    CALL    init_rope_freqs

    ldr     x21, [x19, #TRN_HEAD_DIM]
    lsr     x21, x21, #1                // half_dim
    lsl     x22, x21, #2                // half_bytes
    mov     x23, #0                     // t = 0
Lgpt_init_layout_rope_lp:
    ldr     x12, [x19, #TRN_SEQ]
    cmp     x23, x12
    b.hs    Lgpt_init_layout_ok
    mul     x9, x23, x22
    ldr     x0, [x19, #TRN_BUF_ROPE_COS]
    add     x0, x0, x9
    ldr     x1, [x19, #TRN_BUF_ROPE_SIN]
    add     x1, x1, x9
    ldr     x2, [x19, #TRN_BUF_INV_FREQ]
    mov     x3, x21
    mov     x4, x23
    CALL    compute_rope_cs
    add     x23, x23, #1
    b       Lgpt_init_layout_rope_lp

Lgpt_init_layout_ok:
    mov     x9, #0
    b       Lgpt_init_layout_ret
Lgpt_init_layout_err:
    mov     x9, #-1
Lgpt_init_layout_ret:
    add     sp, sp, #32
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// void gpt_init_weights(void)
// Deterministic Box-Muller init: std=0.02, residual projections (wo, wdown)
// scaled by 1/sqrt(2*L), RMSNorm weights = 1.0.
// ============================================================================
gpt_init_weights:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #32                 // DEVIATION: x86 sub rsp, 24 rounded up to keep sp 16-byte aligned
    // [sp + 0] = std_res (f32), [sp + 8] = layer idx, [sp + 16] = layer_base

    ADRG    x19, g_trn
    ldr     x21, [x19, #TRN_DIM]
    ldr     x22, [x19, #TRN_HIDDEN]
    mul     x23, x21, x21               // D*D
    mul     x24, x21, x22               // D*FF

    // std_res = 0.02 / sqrt(2 * L)
    ldr     x9, [x19, #TRN_LAYERS]
    add     x9, x9, x9
    scvtf   s0, x9
    fsqrt   s0, s0
    ADRG    x14, mf_init_std
    ldr     s1, [x14]
    fdiv    s1, s1, s0
    str     s1, [sp, #0]                // std_res

    add     x20, x19, #TRN_RNG

    // 1. tok_emb [V*D]
    ldr     x0, [x19, #TRN_PARAMS]
    ldr     x1, [x19, #TRN_VOCAB]
    mul     x1, x1, x21
    ADRG    x14, mf_init_std
    ldr     s0, [x14]
    mov     x2, x20
    CALL    init_normal_f32

    // 2. Layers 0 .. L-1
    str     xzr, [sp, #8]
Lgpt_init_weights_layer_lp:
    ldr     x9, [sp, #8]
    ldr     x12, [x19, #TRN_LAYERS]
    cmp     x9, x12
    b.hs    Lgpt_init_weights_final_init
    ldr     x12, [x19, #TRN_LAYER_PARAMS]
    mul     x9, x9, x12
    ldr     x12, [x19, #TRN_POFF_LAYERS]
    add     x9, x9, x12
    lsl     x9, x9, #2
    ldr     x12, [x19, #TRN_PARAMS]
    add     x9, x9, x12
    str     x9, [sp, #16]               // layer_base ptr

    // ln1 [D] = 1.0
    mov     x0, x9
    mov     x1, x21
    CALL    init_ones_f32

    // wq, wk, wv [D*D each]
    ldr     x9, [x19, #TRN_LOFF_WQ]
    lsl     x9, x9, #2
    ldr     x12, [sp, #16]
    add     x9, x9, x12
    mov     x0, x9
    mov     x1, x23
    ADRG    x14, mf_init_std
    ldr     s0, [x14]
    mov     x2, x20
    CALL    init_normal_f32

    ldr     x9, [x19, #TRN_LOFF_WK]
    lsl     x9, x9, #2
    ldr     x12, [sp, #16]
    add     x9, x9, x12
    mov     x0, x9
    mov     x1, x23
    ADRG    x14, mf_init_std
    ldr     s0, [x14]
    mov     x2, x20
    CALL    init_normal_f32

    ldr     x9, [x19, #TRN_LOFF_WV]
    lsl     x9, x9, #2
    ldr     x12, [sp, #16]
    add     x9, x9, x12
    mov     x0, x9
    mov     x1, x23
    ADRG    x14, mf_init_std
    ldr     s0, [x14]
    mov     x2, x20
    CALL    init_normal_f32

    // wo [D*D] with std_res
    ldr     x9, [x19, #TRN_LOFF_WO]
    lsl     x9, x9, #2
    ldr     x12, [sp, #16]
    add     x9, x9, x12
    mov     x0, x9
    mov     x1, x23
    ldr     s0, [sp, #0]
    mov     x2, x20
    CALL    init_normal_f32

    // ln2 [D] = 1.0
    ldr     x9, [x19, #TRN_LOFF_LN2]
    lsl     x9, x9, #2
    ldr     x12, [sp, #16]
    add     x9, x9, x12
    mov     x0, x9
    mov     x1, x21
    CALL    init_ones_f32

    // wgate, wup [FF*D each]
    ldr     x9, [x19, #TRN_LOFF_WGATE]
    lsl     x9, x9, #2
    ldr     x12, [sp, #16]
    add     x9, x9, x12
    mov     x0, x9
    mov     x1, x24
    ADRG    x14, mf_init_std
    ldr     s0, [x14]
    mov     x2, x20
    CALL    init_normal_f32

    ldr     x9, [x19, #TRN_LOFF_WUP]
    lsl     x9, x9, #2
    ldr     x12, [sp, #16]
    add     x9, x9, x12
    mov     x0, x9
    mov     x1, x24
    ADRG    x14, mf_init_std
    ldr     s0, [x14]
    mov     x2, x20
    CALL    init_normal_f32

    // wdown [D*FF] with std_res
    ldr     x9, [x19, #TRN_LOFF_WDOWN]
    lsl     x9, x9, #2
    ldr     x12, [sp, #16]
    add     x9, x9, x12
    mov     x0, x9
    mov     x1, x24
    ldr     s0, [sp, #0]
    mov     x2, x20
    CALL    init_normal_f32

    ldr     x12, [sp, #8]
    add     x12, x12, #1
    str     x12, [sp, #8]
    b       Lgpt_init_weights_layer_lp

Lgpt_init_weights_final_init:
    // 3. final_ln [D] = 1.0
    ldr     x9, [x19, #TRN_POFF_FINAL_LN]
    lsl     x9, x9, #2
    ldr     x12, [x19, #TRN_PARAMS]
    add     x9, x9, x12
    mov     x0, x9
    mov     x1, x21
    CALL    init_ones_f32

    // 4. lm_head [V*D]
    ldr     x9, [x19, #TRN_POFF_LM_HEAD]
    lsl     x9, x9, #2
    ldr     x12, [x19, #TRN_PARAMS]
    add     x9, x9, x12
    mov     x0, x9
    ldr     x1, [x19, #TRN_VOCAB]
    mul     x1, x1, x21
    ADRG    x14, mf_init_std
    ldr     s0, [x14]
    mov     x2, x20
    CALL    init_normal_f32

    add     sp, sp, #32
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// void gpt_free(void)
// ============================================================================
gpt_free:
    PUSH    x19
    ADRG    x19, g_trn

    ldr     x0, [x19, #TRN_ACT_ARENA]
    cbz     x0, Lgpt_free_f_param
    ldr     x1, [x19, #TRN_ACT_ARENA_SZ]
    CALL    sys_munmap
Lgpt_free_f_param:
    ldr     x0, [x19, #TRN_PARAM_ARENA]
    cbz     x0, Lgpt_free_f_toks
    ldr     x1, [x19, #TRN_PARAM_ARENA_SZ]
    CALL    sys_munmap
Lgpt_free_f_toks:
    ldr     x0, [x19, #TRN_TOK_IDS]
    cbz     x0, Lgpt_free_done
    ldr     x1, [x19, #TRN_DATA_SIZE]
    CALL    sys_munmap
Lgpt_free_done:
    POP     x19
    RET

// ============================================================================
// float gpt_forward(const uint32 *x_toks, const uint32 *y_toks,
//                   uint64 cur_B, uint64 cur_T,
//                   uint64 compute_loss, uint64 write_dlogits) -> s0 (loss)
// x0=x_toks, x1=y_toks, x2=cur_B, x3=cur_T, x4=compute_loss, x5=write_dlogits
// ============================================================================
gpt_forward:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #144                // DEVIATION: x86 sub rsp, 136 rounded up to keep sp 16-byte aligned
    // Locals (keep [sp+0..31] free for outgoing stack arguments):
    //   [sp + 32] = x_toks
    //   [sp + 40] = y_toks
    //   [sp + 48] = cur_B
    //   [sp + 56] = cur_T
    //   [sp + 64] = cur_BT (cur_B * cur_T)
    //   [sp + 72] = compute_loss
    //   [sp + 80] = write_dlogits
    //   [sp + 88] = layer_x_stride (max_BT * D * 4)
    //   [sp + 96] = layer idx l
    //   [sp + 104]= cur_layer_w (float* base of layer l params)
    //   [sp + 112]= cur_layer_a (void*  base of layer l LACT)
    //   [sp + 120]= cur_x_in    (layer_x[l])
    //   [sp + 128]= cur_x_out   (layer_x[l+1])
    str     x0, [sp, #32]
    str     x1, [sp, #40]
    str     x2, [sp, #48]
    str     x3, [sp, #56]
    mul     x9, x2, x3
    str     x9, [sp, #64]               // cur_BT
    str     x4, [sp, #72]
    str     x5, [sp, #80]

    ADRG    x19, g_trn
    ldr     x21, [x19, #TRN_DIM]        // D
    ldr     x22, [x19, #TRN_HIDDEN]     // FF

    ldr     x9, [x19, #TRN_BT]
    mul     x9, x9, x21
    lsl     x9, x9, #2
    str     x9, [sp, #88]               // layer_x_stride

    // 1. Embedding lookup: layer_x[0][n, :] = tok_emb[x_toks[n], :]
    ldr     x4, [sp, #32]               // x_toks
    ldr     x5, [x19, #TRN_PARAMS]      // tok_emb
    ldr     x10, [x19, #TRN_BUF_LAYER_X]// dst = layer_x[0]
    ldr     x11, [sp, #64]              // cur_BT
    lsl     x23, x21, #2                // D_bytes
    mov     x24, #0                     // n = 0
Lgpt_forward_emb_lp:
    cmp     x24, x11
    b.hs    Lgpt_forward_emb_done
    ldr     w9, [x4, x24, lsl #2]       // tid
    mul     x9, x9, x23
    add     x1, x5, x9                  // src = tok_emb[tid]
    mov     x3, #0
Lgpt_forward_emb_cp:
    cmp     x3, x23
    b.hs    Lgpt_forward_emb_next
    add     x12, x1, x3
    ldp     q0, q16, [x12]              // ymm0
    add     x13, x10, x3
    stp     q0, q16, [x13]
    add     x3, x3, #32
    b       Lgpt_forward_emb_cp
Lgpt_forward_emb_next:
    add     x10, x10, x23
    add     x24, x24, #1
    b       Lgpt_forward_emb_lp
Lgpt_forward_emb_done:

    // 2. Transformer layers l = 0 .. L-1
    str     xzr, [sp, #96]
Lgpt_forward_layer_lp:
    ldr     x9, [sp, #96]
    ldr     x12, [x19, #TRN_LAYERS]
    cmp     x9, x12
    b.hs    Lgpt_forward_layers_done

    // cur_layer_w = params + (POFF_LAYERS + l * LAYER_PARAMS) * 4
    ldr     x12, [x19, #TRN_LAYER_PARAMS]
    mul     x3, x9, x12
    ldr     x12, [x19, #TRN_POFF_LAYERS]
    add     x3, x3, x12
    lsl     x3, x3, #2
    ldr     x12, [x19, #TRN_PARAMS]
    add     x3, x3, x12
    str     x3, [sp, #104]

    // cur_layer_a = LACT + l * LACT_STRIDE
    ldr     x12, [x19, #TRN_LACT_STRIDE]
    mul     x3, x9, x12
    ldr     x12, [x19, #TRN_BUF_LACT]
    add     x3, x3, x12
    str     x3, [sp, #112]

    // cur_x_in = layer_x[l], cur_x_out = layer_x[l+1]
    ldr     x12, [sp, #88]
    mul     x9, x9, x12
    ldr     x12, [x19, #TRN_BUF_LAYER_X]
    add     x9, x9, x12
    str     x9, [sp, #120]
    ldr     x12, [sp, #88]
    add     x9, x9, x12
    str     x9, [sp, #128]

    // 2a. ln1: ln1_out, ln1_inv = rmsnorm(x_in, W_ln1)
    ldr     x23, [sp, #112]             // cur_layer_a
    ldr     x24, [sp, #104]             // cur_layer_w
    MDL_ACT x0, x23, TRN_OFF_LN1_OUT
    MDL_ACT x1, x23, TRN_OFF_LN1_INV
    ldr     x2, [sp, #120]              // x_in
    mov     x3, x24                     // W_ln1 (LOFF=0)
    ldr     x4, [sp, #64]               // cur_BT
    mov     x5, x21                     // D
    ldr     s0, [x19, #TRN_RMS_EPS]
    CALL    tp_rmsnorm_fwd

    // 2b. Q = ln1_out @ W_q^T
    MDL_ACT x0, x23, TRN_OFF_LN1_OUT
    MDL_WPTR x1, x24, TRN_LOFF_WQ
    MDL_ACT x2, x23, TRN_OFF_Q
    ldr     x3, [sp, #64]               // M = cur_BT
    mov     x4, x21                     // N = D
    mov     x5, x21                     // K = D
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    CALL    tp_sgemm_nt

    // 2c. K = ln1_out @ W_k^T
    MDL_ACT x0, x23, TRN_OFF_LN1_OUT
    MDL_WPTR x1, x24, TRN_LOFF_WK
    MDL_ACT x2, x23, TRN_OFF_K
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x21
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    CALL    tp_sgemm_nt

    // 2d. V = ln1_out @ W_v^T
    MDL_ACT x0, x23, TRN_OFF_LN1_OUT
    MDL_WPTR x1, x24, TRN_LOFF_WV
    MDL_ACT x2, x23, TRN_OFF_V
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x21
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    CALL    tp_sgemm_nt

    // 2e. Split-half RoPE on Q and K (in-place)
    MDL_ACT x0, x23, TRN_OFF_Q
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldr     x3, [sp, #48]               // cur_B
    ldr     x4, [sp, #56]               // cur_T
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #0]
    str     xzr, [sp, #8]               // is_bwd = 0
    CALL    tp_rope_batch

    MDL_ACT x0, x23, TRN_OFF_K
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldr     x3, [sp, #48]
    ldr     x4, [sp, #56]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #0]
    str     xzr, [sp, #8]
    CALL    tp_rope_batch

    // 2f. Causal Multi-Head Self-Attention
    MDL_ACT x0, x23, TRN_OFF_Q
    MDL_ACT x1, x23, TRN_OFF_K
    MDL_ACT x2, x23, TRN_OFF_V
    MDL_ACT x3, x23, TRN_OFF_PROBS
    MDL_ACT x4, x23, TRN_OFF_ATT_OUT
    ldr     x5, [sp, #48]               // cur_B
    ldr     x9, [sp, #56]
    str     x9, [sp, #0]                // cur_T
    ldr     x9, [x19, #TRN_HEADS]
    str     x9, [sp, #8]                // H
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #16]               // hd
    ldr     s0, [x19, #TRN_ATT_SCALE]
    CALL    tp_mha_fwd

    // 2g. O-proj + residual: BUF_DTMP = att_out @ W_o^T; x_mid = x_in + BUF_DTMP
    MDL_ACT x0, x23, TRN_OFF_ATT_OUT
    MDL_WPTR x1, x24, TRN_LOFF_WO
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x21
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    CALL    tp_sgemm_nt

    MDL_ACT x0, x23, TRN_OFF_X_MID
    ldr     x1, [sp, #120]              // x_in
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mul     x3, x3, x21                 // cur_BT * D
    CALL    vec_add3_f32_avx2

    // 2h. ln2: ln2_out, ln2_inv = rmsnorm(x_mid, W_ln2)
    MDL_ACT x0, x23, TRN_OFF_LN2_OUT
    MDL_ACT x1, x23, TRN_OFF_LN2_INV
    MDL_ACT x2, x23, TRN_OFF_X_MID
    MDL_WPTR x3, x24, TRN_LOFF_LN2
    ldr     x4, [sp, #64]
    mov     x5, x21
    ldr     s0, [x19, #TRN_RMS_EPS]
    CALL    tp_rmsnorm_fwd

    // 2i. gate = ln2_out @ W_gate^T, up = ln2_out @ W_up^T
    MDL_ACT x0, x23, TRN_OFF_LN2_OUT
    MDL_WPTR x1, x24, TRN_LOFF_WGATE
    MDL_ACT x2, x23, TRN_OFF_GATE
    ldr     x3, [sp, #64]               // M = cur_BT
    mov     x4, x22                     // N = FF
    mov     x5, x21                     // K = D
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    CALL    tp_sgemm_nt

    MDL_ACT x0, x23, TRN_OFF_LN2_OUT
    MDL_WPTR x1, x24, TRN_LOFF_WUP
    MDL_ACT x2, x23, TRN_OFF_UP
    ldr     x3, [sp, #64]
    mov     x4, x22
    mov     x5, x21
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    CALL    tp_sgemm_nt

    // 2j. SwiGLU: act = silu(gate) * up
    MDL_ACT x0, x23, TRN_OFF_ACT
    MDL_ACT x1, x23, TRN_OFF_GATE
    MDL_ACT x2, x23, TRN_OFF_UP
    ldr     x3, [sp, #64]
    mul     x3, x3, x22                 // cur_BT * FF
    CALL    tp_swiglu_fwd

    // 2k. down_proj + residual: BUF_DTMP = act @ W_down^T; x_out = x_mid + BUF_DTMP
    MDL_ACT x0, x23, TRN_OFF_ACT
    MDL_WPTR x1, x24, TRN_LOFF_WDOWN
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]               // M = cur_BT
    mov     x4, x21                     // N = D
    mov     x5, x22                     // K = FF
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    CALL    tp_sgemm_nt

    ldr     x0, [sp, #128]              // layer_x[l+1]
    MDL_ACT x1, x23, TRN_OFF_X_MID
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mul     x3, x3, x21
    CALL    vec_add3_f32_avx2

    ldr     x12, [sp, #96]
    add     x12, x12, #1
    str     x12, [sp, #96]
    b       Lgpt_forward_layer_lp

Lgpt_forward_layers_done:
    // 3. Final RMSNorm: final_out, final_inv = rmsnorm(layer_x[L], W_final_ln)
    ldr     x9, [x19, #TRN_LAYERS]
    ldr     x12, [sp, #88]
    mul     x9, x9, x12
    ldr     x12, [x19, #TRN_BUF_LAYER_X]
    add     x9, x9, x12                 // layer_x[L]

    ldr     x0, [x19, #TRN_BUF_FINAL_OUT]
    ldr     x1, [x19, #TRN_BUF_FINAL_INV]
    mov     x2, x9
    ldr     x3, [x19, #TRN_POFF_FINAL_LN]
    lsl     x3, x3, #2
    ldr     x12, [x19, #TRN_PARAMS]
    add     x3, x3, x12
    ldr     x4, [sp, #64]               // cur_BT
    mov     x5, x21                     // D
    ldr     s0, [x19, #TRN_RMS_EPS]
    CALL    tp_rmsnorm_fwd

    // 4. LM head: logits = final_out @ W_lm_head^T
    ldr     x0, [x19, #TRN_BUF_FINAL_OUT]
    ldr     x1, [x19, #TRN_POFF_LM_HEAD]
    lsl     x1, x1, #2
    ldr     x12, [x19, #TRN_PARAMS]
    add     x1, x1, x12
    ldr     x2, [x19, #TRN_BUF_LOGITS]
    ldr     x3, [sp, #64]               // M = cur_BT
    ldr     x4, [x19, #TRN_VOCAB]       // N = V
    mov     x5, x21                     // K = D
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    ldr     x9, [x19, #TRN_BUF_WT]
    str     x9, [sp, #8]
    CALL    tp_sgemm_nt

    // 5. Cross-entropy loss (+ optional d_logits)
    // DEVIATION: also zero v16 (VEX vxorps clears the upper ymm0 lanes)
    movi    v0.16b, #0
    movi    v16.16b, #0
    ldr     x12, [sp, #72]
    cbz     x12, Lgpt_forward_ret
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    ldr     x1, [x19, #TRN_BUF_LOSSES]
    ldr     x2, [sp, #40]               // y_toks
    ldr     x3, [sp, #64]               // cur_BT
    ldr     x4, [x19, #TRN_VOCAB]
    ldr     x5, [sp, #80]               // write_dlogits
    CALL    tp_cross_entropy_fwd_bwd

Lgpt_forward_ret:
    add     sp, sp, #144
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// void gpt_backward(const uint32 *x_toks)   x0 = x_toks
// Exact analytical backward pass.
// Assumes BUF_LOGITS holds d_logits from gpt_forward(..., write_dlogits=1).
// ============================================================================
gpt_backward:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #144                // DEVIATION: x86 sub rsp, 136 rounded up to keep sp 16-byte aligned
    // Outgoing stack args: [sp + 0..47]
    // Locals:
    //   [sp + 56] = x_toks
    //   [sp + 64] = BT
    //   [sp + 72] = layer_x_stride (BT * D * 4)
    //   [sp + 80] = l (signed, L-1 down to 0)
    //   [sp + 88] = cur_w  (params base of layer l)
    //   [sp + 96] = cur_dw (grads  base of layer l)
    //   [sp + 104]= cur_a  (LACT   base of layer l)
    //   [sp + 112]= cur_x_in (layer_x[l])
    str     x0, [sp, #56]
    ADRG    x19, g_trn
    ldr     x21, [x19, #TRN_DIM]        // D
    ldr     x22, [x19, #TRN_HIDDEN]     // FF
    ldr     x9, [x19, #TRN_BT]
    str     x9, [sp, #64]
    mul     x9, x9, x21
    lsl     x9, x9, #2
    str     x9, [sp, #72]               // layer_x_stride

    // 0. Zero all parameter gradients
    ldr     x0, [x19, #TRN_GRADS]
    ldr     x1, [x19, #TRN_N_PARAMS]
    CALL    zero_f32_avx2

    // 1. LM head backward:
    //    dW_lm_head += d_logits^T @ final_out  (M=V, N=D, K=BT)
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    ldr     x1, [x19, #TRN_BUF_FINAL_OUT]
    ldr     x2, [x19, #TRN_POFF_LM_HEAD]
    lsl     x2, x2, #2
    ldr     x12, [x19, #TRN_GRADS]
    add     x2, x2, x12
    ldr     x3, [x19, #TRN_VOCAB]       // M = V
    mov     x4, x21                     // N = D
    ldr     x5, [sp, #64]               // K = BT
    mov     x12, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    str     x12, [sp, #0]
    CALL    tp_sgemm

    //    BUF_DTMP = d_logits @ W_lm_head  (M=BT, N=D, K=V)
    ldr     x0, [x19, #TRN_BUF_LOGITS]
    ldr     x1, [x19, #TRN_POFF_LM_HEAD]
    lsl     x1, x1, #2
    ldr     x12, [x19, #TRN_PARAMS]
    add     x1, x1, x12
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]               // M = BT
    mov     x4, x21                     // N = D
    ldr     x5, [x19, #TRN_VOCAB]       // K = V
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    CALL    tp_sgemm

    // 2. Final RMSNorm backward -> BUF_DX, dW_final_ln
    ldr     x9, [x19, #TRN_LAYERS]
    ldr     x12, [sp, #72]
    mul     x9, x9, x12
    ldr     x12, [x19, #TRN_BUF_LAYER_X]
    add     x9, x9, x12                 // layer_x[L]
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_POFF_FINAL_LN]
    lsl     x1, x1, #2
    mov     x5, x1
    ldr     x12, [x19, #TRN_GRADS]
    add     x1, x1, x12                 // dW_final_ln
    ldr     x12, [x19, #TRN_PARAMS]
    add     x5, x5, x12                 // W_final_ln
    ldr     x2, [x19, #TRN_BUF_DTMP]    // dy
    mov     x3, x9                      // x = layer_x[L]
    ldr     x4, [x19, #TRN_BUF_FINAL_INV]
    ldr     x9, [sp, #64]
    str     x9, [sp, #0]                // N = BT
    str     x21, [sp, #8]               // D
    CALL    tp_rmsnorm_bwd

    // 3. Reverse layer loop: l = L - 1 down to 0
    ldr     x9, [x19, #TRN_LAYERS]
    sub     x9, x9, #1
    str     x9, [sp, #80]

Lgpt_backward_bwd_layer_lp:
    ldr     x9, [sp, #80]
    tbnz    x9, #63, Lgpt_backward_emb_bwd   // js

    // Compute cur_w, cur_dw, cur_a, cur_x_in
    ldr     x12, [x19, #TRN_LAYER_PARAMS]
    mul     x3, x9, x12
    ldr     x12, [x19, #TRN_POFF_LAYERS]
    add     x3, x3, x12
    lsl     x3, x3, #2
    mov     x2, x3
    ldr     x12, [x19, #TRN_PARAMS]
    add     x3, x3, x12
    ldr     x12, [x19, #TRN_GRADS]
    add     x2, x2, x12
    str     x3, [sp, #88]               // cur_w
    str     x2, [sp, #96]               // cur_dw

    ldr     x12, [x19, #TRN_LACT_STRIDE]
    mul     x3, x9, x12
    ldr     x12, [x19, #TRN_BUF_LACT]
    add     x3, x3, x12
    str     x3, [sp, #104]              // cur_a

    ldr     x12, [sp, #72]
    mul     x9, x9, x12
    ldr     x12, [x19, #TRN_BUF_LAYER_X]
    add     x9, x9, x12
    str     x9, [sp, #112]              // layer_x[l]

    ldr     x23, [sp, #104]             // cur_a
    ldr     x24, [sp, #88]              // cur_w
    ldr     x20, [sp, #96]              // cur_dw

    // --- 3a. MLP Backward (BUF_DX = d(layer_x[l+1])) ---
    // dW_down += BUF_DX^T @ act  (M=D, N=FF, K=BT)
    ldr     x0, [x19, #TRN_BUF_DX]
    MDL_ACT x1, x23, TRN_OFF_ACT
    MDL_WPTR x2, x20, TRN_LOFF_WDOWN
    mov     x3, x21                     // M = D
    mov     x4, x22                     // N = FF
    ldr     x5, [sp, #64]               // K = BT
    mov     x12, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    str     x12, [sp, #0]
    CALL    tp_sgemm

    // BUF_DACT = BUF_DX @ W_down  (M=BT, N=FF, K=D)
    ldr     x0, [x19, #TRN_BUF_DX]
    MDL_WPTR x1, x24, TRN_LOFF_WDOWN
    ldr     x2, [x19, #TRN_BUF_DACT]
    ldr     x3, [sp, #64]               // M = BT
    mov     x4, x22                     // N = FF
    mov     x5, x21                     // K = D
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    CALL    tp_sgemm

    // SwiGLU backward -> BUF_DGATE, BUF_DUP
    ldr     x0, [x19, #TRN_BUF_DGATE]
    ldr     x1, [x19, #TRN_BUF_DUP]
    ldr     x2, [x19, #TRN_BUF_DACT]
    MDL_ACT x3, x23, TRN_OFF_GATE
    MDL_ACT x4, x23, TRN_OFF_UP
    ldr     x5, [sp, #64]
    mul     x5, x5, x22                 // BT * FF
    CALL    tp_swiglu_bwd

    // dW_gate += BUF_DGATE^T @ ln2_out  (M=FF, N=D, K=BT)
    ldr     x0, [x19, #TRN_BUF_DGATE]
    MDL_ACT x1, x23, TRN_OFF_LN2_OUT
    MDL_WPTR x2, x20, TRN_LOFF_WGATE
    mov     x3, x22                     // M = FF
    mov     x4, x21                     // N = D
    ldr     x5, [sp, #64]               // K = BT
    mov     x12, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    str     x12, [sp, #0]
    CALL    tp_sgemm

    // dW_up += BUF_DUP^T @ ln2_out  (M=FF, N=D, K=BT)
    ldr     x0, [x19, #TRN_BUF_DUP]
    MDL_ACT x1, x23, TRN_OFF_LN2_OUT
    MDL_WPTR x2, x20, TRN_LOFF_WUP
    mov     x3, x22
    mov     x4, x21
    ldr     x5, [sp, #64]
    mov     x12, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    str     x12, [sp, #0]
    CALL    tp_sgemm

    // BUF_DTMP = BUF_DGATE @ W_gate + BUF_DUP @ W_up  (M=BT, N=D, K=FF)
    ldr     x0, [x19, #TRN_BUF_DGATE]
    MDL_WPTR x1, x24, TRN_LOFF_WGATE
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x22
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    CALL    tp_sgemm

    ldr     x0, [x19, #TRN_BUF_DUP]
    MDL_WPTR x1, x24, TRN_LOFF_WUP
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x22
    mov     x12, #SGEMM_BETA_ONE
    str     x12, [sp, #0]
    CALL    tp_sgemm

    // RMSNorm2 backward: BUF_DQ, dW_ln2 += rmsnorm_bwd(BUF_DTMP, x_mid, ln2_inv, W_ln2)
    ldr     x0, [x19, #TRN_BUF_DQ]
    ldr     x1, [x19, #TRN_LOFF_LN2]
    lsl     x1, x1, #2
    mov     x5, x1
    add     x1, x1, x20                 // dW_ln2
    add     x5, x5, x24                 // W_ln2
    ldr     x2, [x19, #TRN_BUF_DTMP]
    MDL_ACT x3, x23, TRN_OFF_X_MID
    MDL_ACT x4, x23, TRN_OFF_LN2_INV
    ldr     x9, [sp, #64]
    str     x9, [sp, #0]
    str     x21, [sp, #8]
    CALL    tp_rmsnorm_bwd

    // Residual add: BUF_DX += BUF_DQ  -> now BUF_DX = d(x_mid)
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_BUF_DQ]
    ldr     x2, [sp, #64]
    mul     x2, x2, x21
    CALL    vec_add_f32_avx2

    // --- 3b. Attention Backward (BUF_DX = d(x_mid)) ---
    // dW_o += BUF_DX^T @ att_out  (M=D, N=D, K=BT)
    ldr     x0, [x19, #TRN_BUF_DX]
    MDL_ACT x1, x23, TRN_OFF_ATT_OUT
    MDL_WPTR x2, x20, TRN_LOFF_WO
    mov     x3, x21
    mov     x4, x21
    ldr     x5, [sp, #64]
    mov     x12, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    str     x12, [sp, #0]
    CALL    tp_sgemm

    // BUF_DTMP = BUF_DX @ W_o  (M=BT, N=D, K=D)
    ldr     x0, [x19, #TRN_BUF_DX]
    MDL_WPTR x1, x24, TRN_LOFF_WO
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x21
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    CALL    tp_sgemm

    // Causal MHA backward -> BUF_DQ, BUF_DK, BUF_DV
    ldr     x0, [x19, #TRN_BUF_DTMP]    // d_out
    MDL_ACT x1, x23, TRN_OFF_Q
    MDL_ACT x2, x23, TRN_OFF_K
    MDL_ACT x3, x23, TRN_OFF_V
    MDL_ACT x4, x23, TRN_OFF_PROBS
    ldr     x5, [x19, #TRN_BUF_DQ]
    ldr     x9, [x19, #TRN_BUF_DK]
    str     x9, [sp, #0]                // dK
    ldr     x9, [x19, #TRN_BUF_DV]
    str     x9, [sp, #8]                // dV
    ldr     x9, [x19, #TRN_BATCH]
    str     x9, [sp, #16]               // B
    ldr     x9, [x19, #TRN_SEQ]
    str     x9, [sp, #24]               // T
    ldr     x9, [x19, #TRN_HEADS]
    str     x9, [sp, #32]               // H
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #40]               // hd
    ldr     s0, [x19, #TRN_ATT_SCALE]
    CALL    tp_mha_bwd

    // RoPE backward on dQ and dK (in-place, angle = -theta)
    ldr     x0, [x19, #TRN_BUF_DQ]
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldr     x3, [x19, #TRN_BATCH]
    ldr     x4, [x19, #TRN_SEQ]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #0]
    mov     x12, #1
    str     x12, [sp, #8]               // is_bwd = 1
    CALL    tp_rope_batch

    ldr     x0, [x19, #TRN_BUF_DK]
    ldr     x1, [x19, #TRN_BUF_ROPE_COS]
    ldr     x2, [x19, #TRN_BUF_ROPE_SIN]
    ldr     x3, [x19, #TRN_BATCH]
    ldr     x4, [x19, #TRN_SEQ]
    ldr     x5, [x19, #TRN_HEADS]
    ldr     x9, [x19, #TRN_HEAD_DIM]
    str     x9, [sp, #0]
    mov     x12, #1
    str     x12, [sp, #8]
    CALL    tp_rope_batch

    // dW_q, dW_k, dW_v += d{Q,K,V}^T @ ln1_out  (M=D, N=D, K=BT)
    ldr     x0, [x19, #TRN_BUF_DQ]
    MDL_ACT x1, x23, TRN_OFF_LN1_OUT
    MDL_WPTR x2, x20, TRN_LOFF_WQ
    mov     x3, x21
    mov     x4, x21
    ldr     x5, [sp, #64]
    mov     x12, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    str     x12, [sp, #0]
    CALL    tp_sgemm

    ldr     x0, [x19, #TRN_BUF_DK]
    MDL_ACT x1, x23, TRN_OFF_LN1_OUT
    MDL_WPTR x2, x20, TRN_LOFF_WK
    mov     x3, x21
    mov     x4, x21
    ldr     x5, [sp, #64]
    mov     x12, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    str     x12, [sp, #0]
    CALL    tp_sgemm

    ldr     x0, [x19, #TRN_BUF_DV]
    MDL_ACT x1, x23, TRN_OFF_LN1_OUT
    MDL_WPTR x2, x20, TRN_LOFF_WV
    mov     x3, x21
    mov     x4, x21
    ldr     x5, [sp, #64]
    mov     x12, #(SGEMM_TRANS_A | SGEMM_BETA_ONE)
    str     x12, [sp, #0]
    CALL    tp_sgemm

    // BUF_DTMP = dQ @ W_q + dK @ W_k + dV @ W_v  (M=BT, N=D, K=D)
    ldr     x0, [x19, #TRN_BUF_DQ]
    MDL_WPTR x1, x24, TRN_LOFF_WQ
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x21
    mov     x12, #SGEMM_BETA_ZERO
    str     x12, [sp, #0]
    CALL    tp_sgemm

    ldr     x0, [x19, #TRN_BUF_DK]
    MDL_WPTR x1, x24, TRN_LOFF_WK
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x21
    mov     x12, #SGEMM_BETA_ONE
    str     x12, [sp, #0]
    CALL    tp_sgemm

    ldr     x0, [x19, #TRN_BUF_DV]
    MDL_WPTR x1, x24, TRN_LOFF_WV
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #64]
    mov     x4, x21
    mov     x5, x21
    mov     x12, #SGEMM_BETA_ONE
    str     x12, [sp, #0]
    CALL    tp_sgemm

    // RMSNorm1 backward: BUF_DQ, dW_ln1 += rmsnorm_bwd(BUF_DTMP, layer_x[l], ln1_inv, W_ln1)
    ldr     x0, [x19, #TRN_BUF_DQ]
    mov     x1, x20                     // dW_ln1 (LOFF=0)
    mov     x5, x24                     // W_ln1  (LOFF=0)
    ldr     x2, [x19, #TRN_BUF_DTMP]
    ldr     x3, [sp, #112]              // layer_x[l]
    MDL_ACT x4, x23, TRN_OFF_LN1_INV
    ldr     x9, [sp, #64]
    str     x9, [sp, #0]
    str     x21, [sp, #8]
    CALL    tp_rmsnorm_bwd

    // Residual add: BUF_DX += BUF_DQ -> now BUF_DX = d(layer_x[l])
    ldr     x0, [x19, #TRN_BUF_DX]
    ldr     x1, [x19, #TRN_BUF_DQ]
    ldr     x2, [sp, #64]
    mul     x2, x2, x21
    CALL    vec_add_f32_avx2

    ldr     x12, [sp, #80]
    sub     x12, x12, #1
    str     x12, [sp, #80]
    b       Lgpt_backward_bwd_layer_lp

Lgpt_backward_emb_bwd:
    // 4. Embedding scatter-add: d_tok_emb[x_toks[n]] += BUF_DX[n]
    // Sequential over n = 0 .. BT-1 -> race-free & deterministic
    ldr     x4, [sp, #56]               // x_toks
    ldr     x5, [x19, #TRN_GRADS]       // d_tok_emb (offset 0)
    ldr     x10, [x19, #TRN_BUF_DX]     // src
    ldr     x11, [sp, #64]              // BT
    lsl     x23, x21, #2                // D_bytes
    mov     x24, #0                     // n = 0
Lgpt_backward_sc_lp:
    cmp     x24, x11
    b.hs    Lgpt_backward_done
    ldr     w9, [x4, x24, lsl #2]       // tid
    mul     x9, x9, x23
    add     x0, x5, x9                  // dst = d_tok_emb[tid]
    mov     x3, #0
Lgpt_backward_sc_add:
    cmp     x3, x23
    b.hs    Lgpt_backward_sc_next
    add     x12, x0, x3
    ldp     q0, q16, [x12]              // ymm0 = dst
    add     x13, x10, x3
    // DEVIATION: vaddps memory operand [r10 + rcx] loaded into scratch ymm1 (v1/v17)
    ldp     q1, q17, [x13]
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v16.4s, v16.4s, v17.4s
    stp     q0, q16, [x12]
    add     x3, x3, #32
    b       Lgpt_backward_sc_add
Lgpt_backward_sc_next:
    add     x10, x10, x23
    add     x24, x24, #1
    b       Lgpt_backward_sc_lp

Lgpt_backward_done:
    add     sp, sp, #144
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// void gpt_adamw_step(float lr)     s0 = lr
// 1. Global L2 grad clipping (clip / (norm + 1e-6))
// 2. Selective decoupled AdamW (wd on 2D weights, 0.0 on 1D RMSNorm weights)
// ============================================================================

// ADAMW_SPAN: tp_adamw_range at float offset [sp + 24], count \cnt,
// wd = 0 when \wdzero = 1, else g_trn.WD
.macro MDL_ADAMW_SPAN cnt, wdzero
    ldr     x9, [sp, #24]
    lsl     x9, x9, #2                  // byte offset
    ldr     x0, [x19, #TRN_PARAMS]
    add     x0, x0, x9
    ldr     x1, [x19, #TRN_GRADS]
    add     x1, x1, x9
    ldr     x2, [x19, #TRN_OPT_M]
    add     x2, x2, x9
    ldr     x3, [x19, #TRN_OPT_V]
    add     x3, x3, x9
    mov     x4, \cnt
    ldr     s0, [sp, #0]
    .if \wdzero
    movi    v1.16b, #0                  // vxorps xmm1, xmm1, xmm1
    .else
    ldr     s1, [x19, #TRN_WD]
    .endif
    ldr     s2, [sp, #4]
    ldr     s3, [sp, #8]
    CALL    tp_adamw_range
    ldr     x12, [sp, #24]
    add     x12, x12, \cnt
    str     x12, [sp, #24]
.endm

gpt_adamw_step:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #48                 // DEVIATION: x86 sub rsp, 40 rounded up to keep sp 16-byte aligned
    // [sp + 0]  = lr (f32)
    // [sp + 4]  = inv_bc1 (f32)
    // [sp + 8]  = inv_bc2 (f32)
    // [sp + 16] = layer idx l
    // [sp + 24] = cur float offset
    str     s0, [sp, #0]
    ADRG    x19, g_trn
    str     s0, [x19, #TRN_LAST_LR]

    // 1. Global L2 norm & clipping
    ldr     x0, [x19, #TRN_GRADS]
    ldr     x1, [x19, #TRN_N_PARAMS]
    CALL    tp_grad_norm                // s0 = total_norm
    str     s0, [x19, #TRN_LAST_GNORM]

    ldr     s1, [x19, #TRN_GRAD_CLIP]
    movi    v2.16b, #0
    fcmp    s1, s2
    b.le    Lgpt_adamw_step_no_clip     // jbe (also taken when unordered)
    ADRG    x14, mf_clip_eps
    // DEVIATION: vaddss memory operand loaded into scratch s4
    ldr     s4, [x14]
    fadd    s0, s0, s4                  // total_norm + 1e-6
    fdiv    s1, s1, s0                  // clip_coef = max_norm / (total_norm + 1e-6)
    ADRG    x14, mf_one
    ldr     s2, [x14]
    fcmp    s1, s2
    b.ge    Lgpt_adamw_step_no_clip     // jae
    ldr     x0, [x19, #TRN_GRADS]
    ldr     x1, [x19, #TRN_N_PARAMS]
    fmov    s0, s1
    CALL    tp_vec_scale
Lgpt_adamw_step_no_clip:

    // 2. Advance FP64 beta1^t, beta2^t -> inv_bc1, inv_bc2
    ldr     d0, [x19, #TRN_B1_POW]
    // DEVIATION: vmulsd memory operands loaded into scratch d4
    ADRG    x14, md_beta1
    ldr     d4, [x14]
    fmul    d0, d0, d4
    str     d0, [x19, #TRN_B1_POW]
    ADRG    x14, md_one
    ldr     d2, [x14]
    fsub    d1, d2, d0                  // 1 - beta1^t
    fdiv    d1, d2, d1                  // inv_bc1
    fcvt    s1, d1
    str     s1, [sp, #4]

    ldr     d0, [x19, #TRN_B2_POW]
    ADRG    x14, md_beta2
    ldr     d4, [x14]
    fmul    d0, d0, d4
    str     d0, [x19, #TRN_B2_POW]
    fsub    d1, d2, d0                  // 1 - beta2^t
    fdiv    d1, d2, d1                  // inv_bc2
    fcvt    s1, d1
    str     s1, [sp, #8]

    ldr     x21, [x19, #TRN_DIM]        // D
    ldr     x22, [x19, #TRN_HIDDEN]     // FF
    mul     x23, x21, x21
    lsl     x23, x23, #2                // 4 * D * D (wq, wk, wv, wo)
    mul     x24, x21, x22
    add     x24, x24, x24, lsl #1       // 3 * D * FF (wgate, wup, wdown)

    str     xzr, [sp, #24]              // float offset = 0

    // tok_emb [V * D] (2D -> decay)
    ldr     x20, [x19, #TRN_VOCAB]
    mul     x20, x20, x21
    MDL_ADAMW_SPAN x20, 0

    // Layers 0 .. L-1
    str     xzr, [sp, #16]
Lgpt_adamw_step_lp:
    ldr     x9, [sp, #16]
    ldr     x12, [x19, #TRN_LAYERS]
    cmp     x9, x12
    b.hs    Lgpt_adamw_step_tail_spans

    // ln1 [D] (1D -> wd=0)
    MDL_ADAMW_SPAN x21, 1
    // wq, wk, wv, wo [4*D*D] (2D -> decay)
    MDL_ADAMW_SPAN x23, 0
    // ln2 [D] (1D -> wd=0)
    MDL_ADAMW_SPAN x21, 1
    // wgate, wup, wdown [3*D*FF] (2D -> decay)
    MDL_ADAMW_SPAN x24, 0

    ldr     x12, [sp, #16]
    add     x12, x12, #1
    str     x12, [sp, #16]
    b       Lgpt_adamw_step_lp

Lgpt_adamw_step_tail_spans:
    // final_ln [D] (1D -> wd=0)
    MDL_ADAMW_SPAN x21, 1
    // lm_head [V * D] (2D -> decay)
    MDL_ADAMW_SPAN x20, 0

    add     sp, sp, #48
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// void gpt_sample(const char *prompt_cstr, uint64 max_gen,
//                 float temp, float topp, uint64 *sample_rng)
// x0=prompt, x1=max_gen, s0=temp, s1=topp, x2=sample_rng
// Decodes \n escapes in prompt, echoes prompt to stdout, generates max_gen
// characters autoregressively with sliding window T, streaming to stdout.
// ============================================================================
gpt_sample:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #48                 // DEVIATION: x86 sub rsp, 40 rounded up to keep sp 16-byte aligned
    // [sp + 0]  = max_gen
    // [sp + 8]  = sample_rng
    // [sp + 16] = temp (f32)
    // [sp + 20] = topp (f32)
    // [sp + 24] = byte scratch (1B)
    str     x1, [sp, #0]
    str     x2, [sp, #8]
    str     s0, [sp, #16]
    str     s1, [sp, #20]

    ADRG    x19, g_trn
    ADRG    x21, sample_tok_buf         // uint32[8192], window of 4096
    mov     x22, #0                     // tok_len = 0

    // Encode prompt_cstr (supporting literal "\n" -> 0x0A) and echo to stdout
    mov     x23, x0
    cbz     x23, Lgpt_sample_chk_empty
Lgpt_sample_p_lp:
    ldrb    w9, [x23]
    cbz     w9, Lgpt_sample_chk_empty
    cmp     w9, #'\\'
    b.ne    Lgpt_sample_p_emit
    ldrb    w12, [x23, #1]
    cmp     w12, #'n'
    b.ne    Lgpt_sample_p_emit
    mov     w9, #10                     // '\n'  (upper bits of eax are zero)
    add     x23, x23, #1
Lgpt_sample_p_emit:
    add     x23, x23, #1
    // Echo byte to stdout (or capture into TUI sample buffer when active)
    and     w24, w9, #0xff              // save raw byte
    LDG     x12, g_sample_capture
    cbz     x12, Lgpt_sample_p_stdout
    mov     w0, w24
    CALL    tui_sample_push_byte
    b       Lgpt_sample_p_map
Lgpt_sample_p_stdout:
    strb    w9, [sp, #24]
    mov     w0, #1
    add     x1, sp, #24
    mov     w2, #1
    CALL    sys_write_all
Lgpt_sample_p_map:

    // Map byte -> token ID via byte_to_id[byte]
    BYTE_TO_TOKEN w9, x24
    // Keep the last 4096 prompt tokens: when the 8192 buffer is full, move
    // its last 4096 tokens to the front in one pass instead of per byte
    cmp     x22, #8192
    b.lo    Lgpt_sample_p_store
    add     x1, x21, #(4096*4)
    mov     x0, x21
    mov     x3, #4096
    MDL_REP_MOVSD
    mov     w22, #4096
Lgpt_sample_p_store:
    str     w9, [x21, x22, lsl #2]
    add     x22, x22, #1
    b       Lgpt_sample_p_lp

Lgpt_sample_chk_empty:
    // Move the last 4096 prompt tokens to the front for the generation loop
    cmp     x22, #4096
    b.ls    Lgpt_sample_p_fits
    add     x1, x21, x22, lsl #2
    sub     x1, x1, #(4096*4)
    mov     x0, x21
    mov     x3, #4096
    MDL_REP_MOVSD
    mov     w22, #4096
Lgpt_sample_p_fits:
    cbnz    x22, Lgpt_sample_gen_start
    str     wzr, [x21]                  // seed with token 0 ('\n')
    mov     x22, #1

Lgpt_sample_gen_start:
    mov     x23, #0                     // gen_i = 0
Lgpt_sample_gen_lp:
    ldr     x12, [sp, #0]
    cmp     x23, x12
    b.hs    Lgpt_sample_done

    // cur_T = min(tok_len, seq_len), start = tok_len - cur_T
    mov     x3, x22
    ldr     x12, [x19, #TRN_SEQ]
    cmp     x3, x12
    b.ls    Lgpt_sample_t_ok
    mov     x3, x12
Lgpt_sample_t_ok:
    mov     x24, x3                     // save cur_T
    sub     x9, x22, x3                 // start
    add     x0, x21, x9, lsl #2         // x_toks = &buf[start]
    mov     x1, #0                      // y_toks = NULL
    mov     x2, #1                      // B = 1
    // x3 = cur_T
    mov     x4, #0                      // compute_loss = 0
    mov     x5, #0                      // write_dlogits = 0
    CALL    gpt_forward

    // last_logits = BUF_LOGITS + (cur_T - 1) * V * 4
    sub     x9, x24, #1
    ldr     x12, [x19, #TRN_VOCAB]
    mul     x9, x9, x12
    lsl     x9, x9, #2
    ldr     x12, [x19, #TRN_BUF_LOGITS]
    add     x9, x9, x12

    // Sample or greedy argmax
    ldr     s0, [sp, #16]               // temp
    movi    v2.16b, #0
    fcmp    s0, s2
    b.gt    Lgpt_sample_do_sample       // ja
    mov     x0, x9
    ldr     x1, [x19, #TRN_VOCAB]
    CALL    argmax_f32
    b       Lgpt_sample_got_tok
Lgpt_sample_do_sample:
    mov     x0, x9                      // logits
    ldr     x1, [x19, #TRN_BUF_SAMPLE_P]// probs
    ldr     x2, [x19, #TRN_VOCAB]       // vocab
    ldr     s1, [sp, #20]               // topp
    ldr     x3, [sp, #8]                // &sample_rng
    CALL    sample_top_p

Lgpt_sample_got_tok:
    mov     x20, x9                     // next_tok
    // Append to sample_tok_buf (slide left by 1 if full at 4096)
    cmp     x22, #4096
    b.lo    Lgpt_sample_append
    mov     x3, #0
Lgpt_sample_shift_lp:
    cmp     x3, #4095
    b.hs    Lgpt_sample_shift_done
    add     x12, x21, x3, lsl #2
    ldr     w9, [x12, #4]
    str     w9, [x21, x3, lsl #2]
    add     x3, x3, #1
    b       Lgpt_sample_shift_lp
Lgpt_sample_shift_done:
    mov     x22, #4095
Lgpt_sample_append:
    str     w20, [x21, x22, lsl #2]
    add     x22, x22, #1

    // Decode token -> byte and stream to stdout (or TUI sample buffer)
    add     x12, x19, x20
    ldrb    w9, [x12, #TRN_ID_TO_BYTE]
    LDG     x12, g_sample_capture
    cbz     x12, Lgpt_sample_g_stdout
    mov     w0, w9
    CALL    tui_sample_push_byte
    b       Lgpt_sample_g_next
Lgpt_sample_g_stdout:
    strb    w9, [sp, #24]
    mov     w0, #1
    add     x1, sp, #24
    mov     w2, #1
    CALL    sys_write_all
Lgpt_sample_g_next:

    add     x23, x23, #1
    b       Lgpt_sample_gen_lp

Lgpt_sample_done:
    add     sp, sp, #48
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// RODATA & BSS
// ============================================================================
    .section __TEXT,__const
    .p2align 4
mf_one:      .float 1.0
mf_init_std: .float 0.02
mf_clip_eps: .float 1.0e-6

    .p2align 4
md_one:      .double 1.0
md_beta1:    .double 0.9
md_beta2:    .double 0.999

BSS g_trn, TRN_SIZE, 6
BSS sample_tok_buf, (8192*4), 6
