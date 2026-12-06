// ============================================================================
// kernels.S — AArch64 / Mach-O port of 03-minigpt-train/kernels.asm
// Forward/Backward neural kernels, PRNG & AdamW (NEON, ymmN = {vN, v(N+16)}).
// Mechanical label-by-label translation; see train.h for the conventions.
// Zero libc, zero libm. Reuses math primitives (fast_expf_avx2, log_f64,
// fast_sincos_f64, softmax_avx2) and the thread pool (tp_run).
//
// Stack arguments: the x86 caller stores them at [rsp+0], [rsp+8], ... before
// `call`; CALL pushes a 16-byte return slot, so x86 entry [rsp+8+8i] is
// [sp, #16+8i] here.
// ============================================================================

#include "train.h"

// ---- local helper macros (unique names) ----
// 8-lane horizontal sum with the x86 association order:
//   vextractf128 t, y, 1 ; vaddps x, x, t ; vhaddps x,x,x ; vhaddps x,x,x
.macro KHSUM8 lo, hi, t
    mov     \t\().16b, \hi\().16b
    fadd    \lo\().4s, \lo\().4s, \t\().4s
    faddp   \lo\().4s, \lo\().4s, \lo\().4s
    faddp   \lo\().4s, \lo\().4s, \lo\().4s
.endm
// vbroadcastss ymmN, xmmN
.macro KBCAST lo, hi
    dup     \lo\().4s, \lo\().s[0]
    mov     \hi\().16b, \lo\().16b
.endm
// vbroadcastss ymmN, [sym]   (uses x12)
.macro KBCASTG lo, hi, sym
    ADRG    x12, \sym
    ld1r    {\lo\().4s}, [x12]
    mov     \hi\().16b, \lo\().16b
.endm
// vxorps ymmN, ymmN, ymmN
.macro KZERO lo, hi
    movi    \lo\().16b, #0
    movi    \hi\().16b, #0
.endm

    .globl zero_f32_avx2
    .globl vec_add_f32_avx2
    .globl vec_add3_f32_avx2
    .globl tp_rmsnorm_fwd
    .globl tp_rmsnorm_bwd
    .globl tp_rope_batch
    .globl tp_mha_fwd
    .globl tp_mha_bwd
    .globl tp_swiglu_fwd
    .globl tp_swiglu_bwd
    .globl tp_cross_entropy_fwd_bwd
    .globl tp_grad_norm
    .globl tp_vec_scale
    .globl tp_adamw_range
    .globl rng_next_u64
    .globl init_normal_f32
    .globl init_ones_f32
    .globl compute_lr

    .text
    .p2align 2

// ============================================================================
// 1. SIMPLE VECTOR HELPERS (arbitrary n)
// ============================================================================

// void zero_f32_avx2(float *dst, uint64 n)       x0=dst, x1=n
// Clobbers x9, x3, x12, ymm0.
zero_f32_avx2:
    KZERO   v0, v16
    mov     w9, #0
Lzero_f32_avx2_lp32:
    add     x3, x9, #32
    cmp     x3, x1
    b.hi    Lzero_f32_avx2_lp8
    add     x12, x0, x9, lsl #2
    stp     q0, q16, [x12]
    stp     q0, q16, [x12, #32]
    stp     q0, q16, [x12, #64]
    stp     q0, q16, [x12, #96]
    add     x9, x9, #32
    b       Lzero_f32_avx2_lp32
Lzero_f32_avx2_lp8:
    add     x3, x9, #8
    cmp     x3, x1
    b.hi    Lzero_f32_avx2_lp1
    add     x12, x0, x9, lsl #2
    stp     q0, q16, [x12]
    add     x9, x9, #8
    b       Lzero_f32_avx2_lp8
Lzero_f32_avx2_lp1:
    cmp     x9, x1
    b.hs    Lzero_f32_avx2_done
    str     wzr, [x0, x9, lsl #2]
    add     x9, x9, #1
    b       Lzero_f32_avx2_lp1
Lzero_f32_avx2_done:
    RET

// void vec_add_f32_avx2(float *dst, const float *src, uint64 n)
// dst[i] += src[i]        x0=dst, x1=src, x2=n.  Clobbers x9, x3, x12, x13, ymm0.
vec_add_f32_avx2:
    mov     w9, #0
Lvec_add_f32_avx2_lp8:
    add     x3, x9, #8
    cmp     x3, x2
    b.hi    Lvec_add_f32_avx2_lp1
    add     x12, x0, x9, lsl #2
    add     x13, x1, x9, lsl #2
    // lanes 0..3 / 4..7 done one half at a time so only ymm0 is used
    ldr     q0, [x12]
    ldr     q16, [x13]
    fadd    v0.4s, v0.4s, v16.4s
    str     q0, [x12]
    ldr     q16, [x12, #16]
    ldr     q0, [x13, #16]
    fadd    v16.4s, v16.4s, v0.4s
    str     q16, [x12, #16]
    add     x9, x9, #8
    b       Lvec_add_f32_avx2_lp8
Lvec_add_f32_avx2_lp1:
    cmp     x9, x2
    b.hs    Lvec_add_f32_avx2_done
    ldr     s0, [x0, x9, lsl #2]
    ldr     s16, [x1, x9, lsl #2]
    fadd    s0, s0, s16
    str     s0, [x0, x9, lsl #2]
    add     x9, x9, #1
    b       Lvec_add_f32_avx2_lp1
Lvec_add_f32_avx2_done:
    RET

// void vec_add3_f32_avx2(float *dst, const float *a, const float *b, uint64 n)
// dst[i] = a[i] + b[i]    x0=dst, x1=a, x2=b, x3=n.  Clobbers x9, x4, x12-x14, ymm0.
vec_add3_f32_avx2:
    mov     w9, #0
Lvec_add3_f32_avx2_lp8:
    add     x4, x9, #8
    cmp     x4, x3
    b.hi    Lvec_add3_f32_avx2_lp1
    add     x12, x1, x9, lsl #2
    add     x13, x2, x9, lsl #2
    add     x14, x0, x9, lsl #2
    ldr     q0, [x12]
    ldr     q16, [x13]
    fadd    v0.4s, v0.4s, v16.4s
    str     q0, [x14]
    ldr     q16, [x12, #16]
    ldr     q0, [x13, #16]
    fadd    v16.4s, v16.4s, v0.4s
    str     q16, [x14, #16]
    add     x9, x9, #8
    b       Lvec_add3_f32_avx2_lp8
Lvec_add3_f32_avx2_lp1:
    cmp     x9, x3
    b.hs    Lvec_add3_f32_avx2_done
    ldr     s0, [x1, x9, lsl #2]
    ldr     s16, [x2, x9, lsl #2]
    fadd    s0, s0, s16
    str     s0, [x0, x9, lsl #2]
    add     x9, x9, #1
    b       Lvec_add3_f32_avx2_lp1
Lvec_add3_f32_avx2_done:
    RET

// Internal helper: float dot_8w(const float *a, const float *b, uint64 n) -> s0
// x0=a, x1=b, x2=n (multiple of 8). Clobbers x9, x2, x12, x13, ymm0, ymm1.
dot_8w:
    KZERO   v0, v16
    mov     w9, #0
    lsl     x2, x2, #2
Ldot_8w_lp:
    cmp     x9, x2
    b.hs    Ldot_8w_red
    add     x12, x0, x9
    add     x13, x1, x9
    ldr     q1, [x12]                   // a lanes 0..3
    ldr     q17, [x13]                  // b lanes 0..3
    fmla    v0.4s, v1.4s, v17.4s
    ldr     q1, [x12, #16]              // a lanes 4..7
    ldr     q17, [x13, #16]             // b lanes 4..7
    fmla    v16.4s, v1.4s, v17.4s
    add     x9, x9, #32
    b       Ldot_8w_lp
Ldot_8w_red:
    KHSUM8  v0, v16, v1
    RET

// Internal helper: void saxpy_8w(float *dst, const float *src, uint64 n, float alpha)
// x0=dst, x1=src, x2=n (multiple of 8), s0=alpha.
// Clobbers x9, x2, x12, x13, ymm0, ymm1.
saxpy_8w:
    KBCAST  v0, v16
    mov     w9, #0
    lsl     x2, x2, #2
Lsaxpy_8w_lp:
    cmp     x9, x2
    b.hs    Lsaxpy_8w_done
    add     x12, x0, x9
    add     x13, x1, x9
    ldr     q1, [x12]
    ldr     q17, [x13]
    fmla    v1.4s, v0.4s, v17.4s        // dst += alpha * src (lanes 0..3)
    str     q1, [x12]
    ldr     q1, [x12, #16]
    ldr     q17, [x13, #16]
    fmla    v1.4s, v16.4s, v17.4s       // lanes 4..7
    str     q1, [x12, #16]
    add     x9, x9, #32
    b       Lsaxpy_8w_lp
Lsaxpy_8w_done:
    RET

// ============================================================================
// 2. RMSNORM FORWARD & BACKWARD (parallel & bit-for-bit deterministic)
// ============================================================================

// void tp_rmsnorm_fwd(float *out, float *inv_rms, const float *x, const float *w,
//                     uint64 N, uint64 D, float eps)
// x0=out, x1=inv_rms, x2=x, x3=w, x4=N, x5=D, s0=eps
tp_rmsnorm_fwd:
    sub     sp, sp, #64                 // 56B job
    stp     x0, x1, [sp, #0]            // out, inv_rms
    stp     x2, x3, [sp, #16]           // x, w
    stp     x4, x5, [sp, #32]           // N, D
    str     s0, [sp, #48]               // eps
    ADRG    x0, rmsnorm_fwd_worker
    mov     x1, sp
    CALL    tp_run
    add     sp, sp, #64
    RET

rmsnorm_fwd_worker:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24

    mov     x20, x2                     // job
    ldr     x10, [x20, #32]             // N
    ldr     x11, [x20, #40]             // D (mult of 8)

    // n0 = (N * tid) / n_threads, n1 = (N * (tid + 1)) / n_threads
    mul     x9, x10, x0
    udiv    x9, x9, x1
    mov     x21, x9                     // n = n0

    add     x9, x0, #1
    mul     x9, x9, x10
    udiv    x9, x9, x1
    mov     x22, x9                     // n1

    ldr     x4, [x20, #0]               // out
    ldr     x5, [x20, #8]               // inv_rms
    ldr     x23, [x20, #16]             // x
    ldr     x24, [x20, #24]             // w
    lsl     x19, x11, #2                // D_bytes = D * 4
    scvtf   s6, x11                     // (float)D
    ADRG    x12, kf_one
    ldr     s7, [x12]
    fdiv    s6, s7, s6                  // inv_D = 1.0f / D
    ldr     s5, [x20, #48]              // eps

Lrmsnorm_fwd_worker_tok_lp:
    cmp     x21, x22
    b.hs    Lrmsnorm_fwd_worker_done
    mul     x9, x21, x19                // n * D * 4
    add     x0, x23, x9                 // x_row
    add     x1, x4, x9                  // out_row

    // Sum x^2
    KZERO   v0, v16
    mov     w3, #0
Lrmsnorm_fwd_worker_ss_lp:
    cmp     x3, x19
    b.hs    Lrmsnorm_fwd_worker_ss_red
    add     x12, x0, x3
    ldp     q1, q17, [x12]
    fmla    v0.4s, v1.4s, v1.4s
    fmla    v16.4s, v17.4s, v17.4s
    add     x3, x3, #32
    b       Lrmsnorm_fwd_worker_ss_lp
Lrmsnorm_fwd_worker_ss_red:
    KHSUM8  v0, v16, v1

    fmul    s0, s0, s6                  // mean(x^2)
    fadd    s0, s0, s5                  // + eps
    fsqrt   s0, s0                      // rms
    fdiv    s0, s7, s0                  // inv_rms = 1 / rms
    str     s0, [x5, x21, lsl #2]
    mov     v2.16b, v0.16b
    KBCAST  v2, v18

    mov     w3, #0
Lrmsnorm_fwd_worker_sc_lp:
    cmp     x3, x19
    b.hs    Lrmsnorm_fwd_worker_tok_next
    add     x12, x0, x3
    ldp     q0, q16, [x12]
    fmul    v0.4s, v0.4s, v2.4s
    fmul    v16.4s, v16.4s, v18.4s
    add     x13, x24, x3
    ldp     q3, q19, [x13]              // w (memory operand, ymm3 is dead)
    fmul    v0.4s, v0.4s, v3.4s
    fmul    v16.4s, v16.4s, v19.4s
    add     x13, x1, x3
    stp     q0, q16, [x13]
    add     x3, x3, #32
    b       Lrmsnorm_fwd_worker_sc_lp
Lrmsnorm_fwd_worker_tok_next:
    add     x21, x21, #1
    b       Lrmsnorm_fwd_worker_tok_lp
Lrmsnorm_fwd_worker_done:
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// void tp_rmsnorm_bwd(float *dx, float *dw, const float *dy, const float *x,
//                     const float *inv_rms, const float *w, uint64 N, uint64 D)
// x0=dx, x1=dw, x2=dy, x3=x, x4=inv_rms, x5=w, [sp+16]=N, [sp+24]=D
tp_rmsnorm_bwd:
    ldr     x10, [sp, #16]              // N
    ldr     x11, [sp, #24]              // D
    sub     sp, sp, #64                 // 64B job
    stp     x0, x1, [sp, #0]            // dx, dw
    stp     x2, x3, [sp, #16]           // dy, x
    stp     x4, x5, [sp, #32]           // inv_rms, w
    stp     x10, x11, [sp, #48]         // N, D

    // Phase A: compute dx (parallel over tokens n)
    ADRG    x0, rmsnorm_bwd_dx_worker
    mov     x1, sp
    CALL    tp_run

    // Phase B: accumulate dw += sum_n dy*x*inv_rms (parallel over 8-float chunks of d)
    ADRG    x0, rmsnorm_bwd_dw_worker
    mov     x1, sp
    CALL    tp_run

    add     sp, sp, #64
    RET

rmsnorm_bwd_dx_worker:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24

    mov     x20, x2                     // job
    ldr     x10, [x20, #48]             // N
    ldr     x11, [x20, #56]             // D

    mul     x9, x10, x0
    udiv    x9, x9, x1
    mov     x21, x9                     // n0

    add     x9, x0, #1
    mul     x9, x9, x10
    udiv    x9, x9, x1
    mov     x22, x9                     // n1

    lsl     x19, x11, #2                // D_bytes
    scvtf   s6, x11
    ADRG    x12, kf_one
    ldr     s7, [x12]
    fdiv    s6, s7, s6                  // inv_D

    ldr     x4, [x20, #0]               // dx
    ldr     x5, [x20, #16]              // dy
    ldr     x23, [x20, #24]             // x
    ldr     x24, [x20, #40]             // w

Lrmsnorm_bwd_dx_worker_tok_lp:
    cmp     x21, x22
    b.hs    Lrmsnorm_bwd_dx_worker_done
    mul     x9, x21, x19                // n * D * 4
    add     x0, x23, x9                 // x_row
    add     x1, x5, x9                  // dy_row
    add     x2, x4, x9                  // dx_row

    // dot = sum_d (dy[d] * w[d] * x[d])
    KZERO   v0, v16
    mov     w3, #0
Lrmsnorm_bwd_dx_worker_dot_lp:
    cmp     x3, x19
    b.hs    Lrmsnorm_bwd_dx_worker_dot_red
    add     x12, x1, x3
    ldp     q1, q17, [x12]              // dy
    add     x12, x24, x3
    ldp     q4, q20, [x12]              // w (memory operand via dead ymm4)
    fmul    v1.4s, v1.4s, v4.4s         // dy * w
    fmul    v17.4s, v17.4s, v20.4s
    add     x12, x0, x3
    ldp     q4, q20, [x12]              // x
    fmla    v0.4s, v1.4s, v4.4s         // += (dy * w) * x
    fmla    v16.4s, v17.4s, v20.4s
    add     x3, x3, #32
    b       Lrmsnorm_bwd_dx_worker_dot_lp
Lrmsnorm_bwd_dx_worker_dot_red:
    KHSUM8  v0, v16, v1                 // s0 = dot

    ldr     x9, [x20, #32]              // inv_rms ptr
    ldr     s2, [x9, x21, lsl #2]       // r = inv_rms[n]
    fmul    s3, s2, s2                  // r^2
    fmul    s0, s0, s3                  // dot * r^2
    fmul    s0, s0, s6                  // c = dot * r^2 / D
    KBCAST  v2, v18                     // r
    mov     v3.16b, v0.16b
    KBCAST  v3, v19                     // c

    mov     w3, #0
Lrmsnorm_bwd_dx_worker_dx_lp:
    cmp     x3, x19
    b.hs    Lrmsnorm_bwd_dx_worker_tok_next
    add     x12, x1, x3
    ldp     q0, q16, [x12]              // dy
    add     x12, x24, x3
    ldp     q4, q20, [x12]              // w
    fmul    v0.4s, v0.4s, v4.4s         // dy * w
    fmul    v16.4s, v16.4s, v20.4s
    add     x12, x0, x3
    ldp     q4, q20, [x12]              // x
    fmls    v0.4s, v3.4s, v4.4s         // dy * w - c * x
    fmls    v16.4s, v19.4s, v20.4s
    fmul    v0.4s, v0.4s, v2.4s         // r * (dy * w - c * x)
    fmul    v16.4s, v16.4s, v18.4s
    add     x12, x2, x3
    stp     q0, q16, [x12]
    add     x3, x3, #32
    b       Lrmsnorm_bwd_dx_worker_dx_lp
Lrmsnorm_bwd_dx_worker_tok_next:
    add     x21, x21, #1
    b       Lrmsnorm_bwd_dx_worker_tok_lp
Lrmsnorm_bwd_dx_worker_done:
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// Phase B: parallel over 8-float channel blocks c = 0 .. (D/8)-1
// Deterministic sequential accumulation over n = 0 .. N-1!
rmsnorm_bwd_dw_worker:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24

    mov     x20, x2                     // job
    ldr     x10, [x20, #48]             // N
    ldr     x11, [x20, #56]             // D
    lsr     x3, x11, #3                 // n_blocks = D / 8

    mul     x9, x3, x0
    udiv    x9, x9, x1
    mov     x21, x9                     // b0

    add     x9, x0, #1
    mul     x9, x9, x3
    udiv    x9, x9, x1
    mov     x22, x9                     // b1

    lsl     x19, x11, #2                // D_bytes
    ldr     x4, [x20, #8]               // dw
    ldr     x5, [x20, #16]              // dy
    ldr     x23, [x20, #24]             // x
    ldr     x24, [x20, #32]             // inv_rms

Lrmsnorm_bwd_dw_worker_blk_lp:
    cmp     x21, x22
    b.hs    Lrmsnorm_bwd_dw_worker_done
    lsl     x9, x21, #5                 // byte_off = blk * 32
    add     x12, x4, x9
    ldp     q0, q16, [x12]              // accumulate onto existing dw!
    add     x0, x5, x9                  // dy_ptr
    add     x1, x23, x9                 // x_ptr

    mov     w3, #0                      // n = 0
Lrmsnorm_bwd_dw_worker_n_lp:
    cmp     x3, x10
    b.hs    Lrmsnorm_bwd_dw_worker_blk_store
    add     x13, x24, x3, lsl #2
    ld1r    {v1.4s}, [x13]              // inv_rms[n]
    mov     v17.16b, v1.16b
    ldp     q2, q18, [x0]               // dy[n, d..d+7]
    ldp     q3, q19, [x1]               // x (memory operand via dead ymm3)
    fmul    v2.4s, v2.4s, v3.4s         // dy * x
    fmul    v18.4s, v18.4s, v19.4s
    fmla    v0.4s, v2.4s, v1.4s         // += dy * x * inv_rms[n]
    fmla    v16.4s, v18.4s, v17.4s
    add     x0, x0, x19
    add     x1, x1, x19
    add     x3, x3, #1
    b       Lrmsnorm_bwd_dw_worker_n_lp

Lrmsnorm_bwd_dw_worker_blk_store:
    add     x12, x4, x9
    stp     q0, q16, [x12]
    add     x21, x21, #1
    b       Lrmsnorm_bwd_dw_worker_blk_lp
Lrmsnorm_bwd_dw_worker_done:
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// 3. SPLIT-HALF RoPE FORWARD & BACKWARD (batched [B, T, H, hd])
// ============================================================================

// void tp_rope_batch(float *x, const float *cos_tab, const float *sin_tab,
//                    uint64 B, uint64 T, uint64 H, uint64 hd, uint64 is_bwd)
// x0=x, x1=cos_tab, x2=sin_tab, x3=B, x4=T, x5=H, [sp+16]=hd, [sp+24]=is_bwd
tp_rope_batch:
    ldr     x10, [sp, #16]              // hd
    ldr     x11, [sp, #24]              // is_bwd
    sub     sp, sp, #64
    stp     x0, x1, [sp, #0]            // x, cos_tab
    stp     x2, x3, [sp, #16]           // sin_tab, B
    stp     x4, x5, [sp, #32]           // T, H
    stp     x10, x11, [sp, #48]         // hd, is_bwd
    ADRG    x0, rope_batch_worker
    mov     x1, sp
    CALL    tp_run
    add     sp, sp, #64
    RET

rope_batch_worker:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24

    mov     x20, x2                     // job
    ldr     x10, [x20, #24]             // B
    ldr     x12, [x20, #32]
    mul     x10, x10, x12               // BT = B * T

    mul     x9, x10, x0
    udiv    x9, x9, x1
    mov     x21, x9                     // n = n0

    add     x9, x0, #1
    mul     x9, x9, x10
    udiv    x9, x9, x1
    mov     x22, x9                     // n1

    ldr     x4, [x20, #48]              // hd
    mov     x5, x4
    lsr     x5, x5, #1
    lsl     x5, x5, #2                  // half_bytes = (hd/2) * 4
    add     x10, x5, x5                 // head_bytes = hd * 4
    ldr     x11, [x20, #40]             // H
    mul     x23, x11, x10               // tok_bytes = H * hd * 4 = D * 4
    ldr     x24, [x20, #56]             // is_bwd

Lrope_batch_worker_tok_lp:
    cmp     x21, x22
    b.hs    Lrope_batch_worker_done
    // t = n % T
    ldr     x12, [x20, #32]
    udiv    x9, x21, x12
    msub    x2, x9, x12, x21            // rdx = t
    mov     x9, x2
    mul     x9, x9, x5                  // t * half_bytes
    ldr     x1, [x20, #8]
    add     x1, x1, x9                  // cos_t
    ldr     x2, [x20, #16]
    add     x2, x2, x9                  // sin_t

    mul     x0, x21, x23
    ldr     x12, [x20, #0]
    add     x0, x0, x12                 // x_tok = x + n * D * 4

    mov     x3, x11                     // H heads
Lrope_batch_worker_head_lp:
    cbz     x3, Lrope_batch_worker_tok_next
    add     x19, x0, x5                 // x2_ptr
    mov     w9, #0
    cbnz    x24, Lrope_batch_worker_dim_bwd

Lrope_batch_worker_dim_fwd:
    cmp     x9, x5
    b.hs    Lrope_batch_worker_head_next
    add     x12, x0, x9
    add     x13, x19, x9
    add     x15, x1, x9
    add     x16, x2, x9
    ldp     q0, q16, [x12]              // x1
    ldp     q1, q17, [x13]              // x2
    ldp     q2, q18, [x15]              // cos
    ldp     q3, q19, [x16]              // sin
    fmul    v4.4s, v0.4s, v2.4s         // x1 * cos
    fmul    v20.4s, v16.4s, v18.4s
    fmls    v4.4s, v1.4s, v3.4s         // x1 * cos - x2 * sin
    fmls    v20.4s, v17.4s, v19.4s
    fmul    v5.4s, v1.4s, v2.4s         // x2 * cos
    fmul    v21.4s, v17.4s, v18.4s
    fmla    v5.4s, v0.4s, v3.4s         // x2 * cos + x1 * sin
    fmla    v21.4s, v16.4s, v19.4s
    stp     q4, q20, [x12]
    stp     q5, q21, [x13]
    add     x9, x9, #32
    b       Lrope_batch_worker_dim_fwd

Lrope_batch_worker_dim_bwd:
    cmp     x9, x5
    b.hs    Lrope_batch_worker_head_next
    add     x12, x0, x9
    add     x13, x19, x9
    add     x15, x1, x9
    add     x16, x2, x9
    ldp     q0, q16, [x12]              // dy1
    ldp     q1, q17, [x13]              // dy2
    ldp     q2, q18, [x15]              // cos
    ldp     q3, q19, [x16]              // sin
    fmul    v4.4s, v0.4s, v2.4s         // dy1 * cos
    fmul    v20.4s, v16.4s, v18.4s
    fmla    v4.4s, v1.4s, v3.4s         // dy1 * cos + dy2 * sin
    fmla    v20.4s, v17.4s, v19.4s
    fmul    v5.4s, v1.4s, v2.4s         // dy2 * cos
    fmul    v21.4s, v17.4s, v18.4s
    fmls    v5.4s, v0.4s, v3.4s         // dy2 * cos - dy1 * sin
    fmls    v21.4s, v16.4s, v19.4s
    stp     q4, q20, [x12]
    stp     q5, q21, [x13]
    add     x9, x9, #32
    b       Lrope_batch_worker_dim_bwd

Lrope_batch_worker_head_next:
    add     x0, x0, x10
    sub     x3, x3, #1
    b       Lrope_batch_worker_head_lp

Lrope_batch_worker_tok_next:
    add     x21, x21, #1
    b       Lrope_batch_worker_tok_lp
Lrope_batch_worker_done:
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// 4. CAUSAL MULTI-HEAD SELF-ATTENTION FORWARD & BACKWARD
//    Parallel over (b, h) in 0 .. B*H - 1 (zero races, 100% deterministic!)
// ============================================================================

// void tp_mha_fwd(const float *Q, const float *K, const float *V,
//                 float *P, float *out,
//                 uint64 B, uint64 T, uint64 H, uint64 hd, float scale)
// x0=Q, x1=K, x2=V, x3=P, x4=out, x5=B,
// [sp+16]=T, [sp+24]=H, [sp+32]=hd, s0=scale
tp_mha_fwd:
    ldr     x10, [sp, #16]              // T
    ldr     x11, [sp, #24]              // H
    ldr     x9, [sp, #32]               // hd
    sub     sp, sp, #96                 // 80B job
    stp     x0, x1, [sp, #0]            // Q, K
    stp     x2, x3, [sp, #16]           // V, P
    stp     x4, x5, [sp, #32]           // out, B
    stp     x10, x11, [sp, #48]         // T, H
    str     x9, [sp, #64]               // hd
    str     s0, [sp, #72]               // scale
    ADRG    x0, mha_fwd_worker
    mov     x1, sp
    CALL    tp_run
    add     sp, sp, #96
    RET

mha_fwd_worker:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #96
    // Locals:
    //   [sp + 0]  = job
    //   [sp + 8]  = bh_cur
    //   [sp + 16] = bh_end
    //   [sp + 24] = D_bytes (H * hd * 4)
    //   [sp + 32] = T_bytes (T * 4)
    //   [sp + 40] = q_bh
    //   [sp + 48] = k_bh
    //   [sp + 56] = v_bh
    //   [sp + 64] = out_bh
    //   [sp + 72] = p_bh
    //   [sp + 80] = i_cur
    str     x2, [sp, #0]
    mov     x20, x2

    ldr     x3, [x20, #40]              // B
    ldr     x12, [x20, #56]
    mul     x3, x3, x12                 // total_bh = B * H

    mul     x9, x3, x0
    udiv    x9, x9, x1
    str     x9, [sp, #8]                // bh0

    add     x9, x0, #1
    mul     x9, x9, x3
    udiv    x9, x9, x1
    str     x9, [sp, #16]               // bh1

    ldr     x9, [x20, #56]              // H
    ldr     x12, [x20, #64]
    mul     x9, x9, x12                 // D = H * hd
    lsl     x9, x9, #2
    str     x9, [sp, #24]               // D_bytes
    ldr     x9, [x20, #48]              // T
    lsl     x9, x9, #2
    str     x9, [sp, #32]               // T_bytes

Lmha_fwd_worker_bh_lp:
    ldr     x9, [sp, #8]
    ldr     x12, [sp, #16]
    cmp     x9, x12
    b.hs    Lmha_fwd_worker_done
    ldr     x20, [sp, #0]

    // b = bh / H, h = bh % H
    ldr     x12, [x20, #56]
    udiv    x13, x9, x12
    msub    x2, x13, x12, x9            // rdx = h
    mov     x9, x13                     // rax = b
    // base_off = b * T * D_bytes + h * hd * 4
    ldr     x12, [x20, #48]
    mul     x9, x9, x12
    ldr     x12, [sp, #24]
    mul     x9, x9, x12                 // b * T * D_bytes
    ldr     x12, [x20, #64]
    mul     x2, x2, x12
    lsl     x2, x2, #2                  // h * hd * 4
    add     x9, x9, x2                  // head byte offset in Q/K/V/out

    ldr     x3, [x20, #0]
    add     x3, x3, x9
    str     x3, [sp, #40]               // q_bh
    ldr     x3, [x20, #8]
    add     x3, x3, x9
    str     x3, [sp, #48]               // k_bh
    ldr     x3, [x20, #16]
    add     x3, x3, x9
    str     x3, [sp, #56]               // v_bh
    ldr     x3, [x20, #32]
    add     x3, x3, x9
    str     x3, [sp, #64]               // out_bh

    // p_bh = P + bh * T * T * 4
    ldr     x9, [sp, #8]
    ldr     x12, [x20, #48]
    mul     x9, x9, x12
    ldr     x12, [sp, #32]
    mul     x9, x9, x12
    ldr     x12, [x20, #24]
    add     x9, x9, x12
    str     x9, [sp, #72]               // p_bh

    str     xzr, [sp, #80]              // i = 0
Lmha_fwd_worker_i_lp:
    ldr     x21, [sp, #80]
    ldr     x20, [sp, #0]
    ldr     x12, [x20, #48]
    cmp     x21, x12                    // i < T
    b.hs    Lmha_fwd_worker_bh_next

    // q_i = q_bh + i * D_bytes
    ldr     x12, [sp, #24]
    mul     x9, x21, x12
    ldr     x22, [sp, #40]
    add     x22, x22, x9                // x22 = q_i
    ldr     x23, [sp, #64]
    add     x23, x23, x9                // x23 = out_i

    // p_row = p_bh + i * T_bytes
    ldr     x12, [sp, #32]
    mul     x9, x21, x12
    ldr     x24, [sp, #72]
    add     x24, x24, x9                // x24 = p_row

    // Compute scores[0..i]: p_row[j] = dot(q_i, k_j) * scale
    ldr     x19, [sp, #48]              // k_j = k_bh
    mov     w4, #0                      // j = 0
Lmha_fwd_worker_j_sc_lp:
    cmp     x4, x21
    b.hi    Lmha_fwd_worker_do_sm
    mov     x0, x22                     // q_i
    mov     x1, x19                     // k_j
    ldr     x2, [x20, #64]              // hd
    CALL    dot_8w                      // s0 = dot (preserves x4, x19..x24, x10, x11)
    ldr     s1, [x20, #72]              // scale (memory operand via dead xmm1)
    fmul    s0, s0, s1                  // * scale
    str     s0, [x24, x4, lsl #2]
    ldr     x12, [sp, #24]
    add     x19, x19, x12               // k_j += D_bytes
    add     x4, x4, #1
    b       Lmha_fwd_worker_j_sc_lp

Lmha_fwd_worker_do_sm:
    mov     x0, x24                     // p_row
    add     x1, x21, #1                 // len = i + 1
    CALL    softmax_avx2

    // Zero out_i (hd floats, mult of 8)
    ldr     x20, [sp, #0]
    ldr     x3, [x20, #64]
    lsl     x3, x3, #2
    KZERO   v0, v16
    mov     w9, #0
Lmha_fwd_worker_zero_o:
    cmp     x9, x3
    b.hs    Lmha_fwd_worker_v_accum
    add     x12, x23, x9
    stp     q0, q16, [x12]
    add     x9, x9, #32
    b       Lmha_fwd_worker_zero_o

Lmha_fwd_worker_v_accum:
    ldr     x19, [sp, #56]              // v_j = v_bh
    mov     w4, #0                      // j = 0
Lmha_fwd_worker_j_v_lp:
    cmp     x4, x21
    b.hi    Lmha_fwd_worker_i_next
    ldr     s0, [x24, x4, lsl #2]       // p_row[j]
    mov     x0, x23                     // out_i
    mov     x1, x19                     // v_j
    ldr     x2, [x20, #64]              // hd
    CALL    saxpy_8w
    ldr     x12, [sp, #24]
    add     x19, x19, x12               // v_j += D_bytes
    add     x4, x4, #1
    b       Lmha_fwd_worker_j_v_lp

Lmha_fwd_worker_i_next:
    ldr     x9, [sp, #80]
    add     x9, x9, #1
    str     x9, [sp, #80]
    b       Lmha_fwd_worker_i_lp

Lmha_fwd_worker_bh_next:
    ldr     x9, [sp, #8]
    add     x9, x9, #1
    str     x9, [sp, #8]
    b       Lmha_fwd_worker_bh_lp

Lmha_fwd_worker_done:
    add     sp, sp, #96
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// void tp_mha_bwd(const float *d_out, const float *Q, const float *K,
//                 const float *V, const float *P,
//                 float *dQ, float *dK, float *dV,
//                 uint64 B, uint64 T, uint64 H, uint64 hd, float scale)
//   x0=d_out, x1=Q, x2=K, x3=V, x4=P, x5=dQ
//   [sp+16]=dK, [sp+24]=dV, [sp+32]=B, [sp+40]=T, [sp+48]=H, [sp+56]=hd
//   s0=scale
tp_mha_bwd:
    // Load stack args before the pushes
    ldr     x9, [sp, #16]               // dK
    ldr     x10, [sp, #24]              // dV
    ldr     x11, [sp, #32]              // B
    PUSH    x19
    PUSH    x21
    PUSH    x22
    // 3 PUSHes = 48B -> entry [sp+40] is at [sp+88], +48 at +96, +56 at +104
    ldr     x19, [sp, #88]              // T
    ldr     x21, [sp, #96]              // H
    ldr     x22, [sp, #104]             // hd
    sub     sp, sp, #112

    stp     x0, x1, [sp, #0]            // d_out, Q
    stp     x2, x3, [sp, #16]           // K, V
    stp     x4, x5, [sp, #32]           // P, dQ
    stp     x9, x10, [sp, #48]          // dK, dV
    stp     x11, x19, [sp, #64]         // B, T
    stp     x21, x22, [sp, #80]         // H, hd
    str     s0, [sp, #96]               // scale

    ADRG    x0, mha_bwd_worker
    mov     x1, sp
    CALL    tp_run

    add     sp, sp, #112
    POP     x22
    POP     x21
    POP     x19
    RET

mha_bwd_worker:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    // Reserve fixed locals (128B) + dynamic dP buffer on stack (T * 4, aligned to 32B)
    mov     x20, sp                     // frame pointer to restore sp cleanly!
    sub     sp, sp, #128
    ldr     x9, [x2, #72]               // T
    lsl     x9, x9, #2                  // T * 4
    add     x9, x9, #31
    and     x9, x9, #-32
    mov     x12, sp
    sub     x12, x12, x9
    and     sp, x12, #-32               // 32B aligned!
    // [sp] is dP[0..T-1] buffer!
    // Locals relative to x20 (rbp):
    //   [x20 - 8]   = job
    //   [x20 - 16]  = bh_cur
    //   [x20 - 24]  = bh_end
    //   [x20 - 32]  = D_bytes
    //   [x20 - 40]  = T_bytes
    //   [x20 - 48]  = do_bh
    //   [x20 - 56]  = q_bh
    //   [x20 - 64]  = k_bh
    //   [x20 - 72]  = v_bh
    //   [x20 - 80]  = p_bh
    //   [x20 - 88]  = dq_bh
    //   [x20 - 96]  = dk_bh
    //   [x20 - 104] = dv_bh
    //   [x20 - 112] = i_cur
    //   [x20 - 120] = dP_ptr (= sp)
    stur    x2, [x20, #-8]
    mov     x12, sp
    stur    x12, [x20, #-120]

    mov     x10, x2                     // job
    ldr     x3, [x10, #64]              // B
    ldr     x12, [x10, #80]
    mul     x3, x3, x12                 // total_bh = B * H

    mul     x9, x3, x0
    udiv    x9, x9, x1
    stur    x9, [x20, #-16]             // bh0

    add     x9, x0, #1
    mul     x9, x9, x3
    udiv    x9, x9, x1
    stur    x9, [x20, #-24]             // bh1

    ldr     x9, [x10, #80]              // H
    ldr     x12, [x10, #88]
    mul     x9, x9, x12                 // D = H * hd
    lsl     x9, x9, #2
    stur    x9, [x20, #-32]             // D_bytes
    ldr     x9, [x10, #72]              // T
    lsl     x9, x9, #2
    stur    x9, [x20, #-40]             // T_bytes

Lmha_bwd_worker_bh_lp:
    ldur    x9, [x20, #-16]
    ldur    x12, [x20, #-24]
    cmp     x9, x12
    b.hs    Lmha_bwd_worker_done
    ldur    x10, [x20, #-8]             // job

    ldr     x12, [x10, #80]
    udiv    x13, x9, x12
    msub    x2, x13, x12, x9            // rdx = h
    mov     x9, x13                     // rax = b
    ldr     x12, [x10, #72]
    mul     x9, x9, x12
    ldur    x12, [x20, #-32]
    mul     x9, x9, x12                 // b * T * D_bytes
    ldr     x12, [x10, #88]
    mul     x2, x2, x12
    lsl     x2, x2, #2                  // h * hd * 4
    add     x9, x9, x2                  // head offset

    ldr     x3, [x10, #0]
    add     x3, x3, x9
    stur    x3, [x20, #-48]             // do_bh
    ldr     x3, [x10, #8]
    add     x3, x3, x9
    stur    x3, [x20, #-56]             // q_bh
    ldr     x3, [x10, #16]
    add     x3, x3, x9
    stur    x3, [x20, #-64]             // k_bh
    ldr     x3, [x10, #24]
    add     x3, x3, x9
    stur    x3, [x20, #-72]             // v_bh
    ldr     x3, [x10, #40]
    add     x3, x3, x9
    stur    x3, [x20, #-88]             // dq_bh
    ldr     x3, [x10, #48]
    add     x3, x3, x9
    stur    x3, [x20, #-96]             // dk_bh
    ldr     x3, [x10, #56]
    add     x3, x3, x9
    stur    x3, [x20, #-104]            // dv_bh

    // p_bh = P + bh * T * T_bytes
    ldur    x9, [x20, #-16]
    ldr     x12, [x10, #72]
    mul     x9, x9, x12
    ldur    x12, [x20, #-40]
    mul     x9, x9, x12
    ldr     x12, [x10, #32]
    add     x9, x9, x12
    stur    x9, [x20, #-80]             // p_bh

    // Zero dK_bh and dV_bh for all j = 0 .. T-1
    ldur    x0, [x20, #-96]             // dk_j
    ldur    x1, [x20, #-104]            // dv_j
    ldr     x3, [x10, #72]              // T
    ldr     x4, [x10, #88]
    lsl     x4, x4, #2                  // hd_bytes
    KZERO   v0, v16
Lmha_bwd_worker_z_kv_lp:
    cbz     x3, Lmha_bwd_worker_start_i
    mov     w9, #0
Lmha_bwd_worker_z_kv_d:
    cmp     x9, x4
    b.hs    Lmha_bwd_worker_z_kv_next
    add     x12, x0, x9
    stp     q0, q16, [x12]
    add     x12, x1, x9
    stp     q0, q16, [x12]
    add     x9, x9, #32
    b       Lmha_bwd_worker_z_kv_d
Lmha_bwd_worker_z_kv_next:
    ldur    x12, [x20, #-32]
    add     x0, x0, x12
    add     x1, x1, x12
    sub     x3, x3, #1
    b       Lmha_bwd_worker_z_kv_lp

Lmha_bwd_worker_start_i:
    stur    xzr, [x20, #-112]           // i = 0
Lmha_bwd_worker_i_lp:
    ldur    x21, [x20, #-112]
    ldur    x10, [x20, #-8]
    ldr     x12, [x10, #72]
    cmp     x21, x12                    // i < T
    b.hs    Lmha_bwd_worker_bh_next

    // row byte offset = i * D_bytes
    ldur    x12, [x20, #-32]
    mul     x9, x21, x12
    ldur    x22, [x20, #-48]
    add     x22, x22, x9                // x22 = do_i
    ldur    x12, [x20, #-40]
    mul     x9, x21, x12
    ldur    x24, [x20, #-80]
    add     x24, x24, x9                // x24 = p_row
    ldur    x23, [x20, #-120]           // x23 = dP scratch

    // Pass 1: dP[j] = dot(do_i, v_j) and dV_j += p_row[j] * do_i for j = 0..i
    ldur    x19, [x20, #-72]            // v_j
    ldur    x5, [x20, #-104]            // dv_j
    mov     w4, #0                      // j = 0
Lmha_bwd_worker_p1_lp:
    cmp     x4, x21
    b.hi    Lmha_bwd_worker_p2_sm
    mov     x0, x22                     // do_i
    mov     x1, x19                     // v_j
    ldr     x2, [x10, #88]              // hd
    CALL    dot_8w                      // s0 = dP[j]
    str     s0, [x23, x4, lsl #2]

    ldr     s0, [x24, x4, lsl #2]       // p_row[j]
    mov     x0, x5                      // dv_j
    mov     x1, x22                     // do_i
    ldr     x2, [x10, #88]              // hd
    CALL    saxpy_8w

    ldur    x12, [x20, #-32]
    add     x19, x19, x12
    add     x5, x5, x12
    add     x4, x4, #1
    b       Lmha_bwd_worker_p1_lp

    // Pass 2: Softmax backward: dot_p_dp = sum_{j=0..i} P[j]*dP[j],
    //         dS[j] = P[j] * (dP[j] - dot_p_dp) * scale -> stored in dP[j]
Lmha_bwd_worker_p2_sm:
    movi    v2.16b, #0                  // dot_p_dp
    mov     w4, #0
Lmha_bwd_worker_p2_dot:
    cmp     x4, x21
    b.hi    Lmha_bwd_worker_p2_ds
    ldr     s0, [x24, x4, lsl #2]
    ldr     s1, [x23, x4, lsl #2]       // memory operand via dead xmm1
    fmadd   s2, s0, s1, s2              // xmm2 += xmm0 * dP[j]
    add     x4, x4, #1
    b       Lmha_bwd_worker_p2_dot

Lmha_bwd_worker_p2_ds:
    ldr     s3, [x10, #96]              // scale
    mov     w4, #0
Lmha_bwd_worker_p2_ds_lp:
    cmp     x4, x21
    b.hi    Lmha_bwd_worker_p3_qk
    ldr     s0, [x23, x4, lsl #2]       // dP[j]
    fsub    s0, s0, s2                  // dP[j] - dot_p_dp
    ldr     s1, [x24, x4, lsl #2]
    fmul    s0, s0, s1                  // * P[j]
    fmul    s0, s0, s3                  // * scale
    str     s0, [x23, x4, lsl #2]       // dS[j]
    add     x4, x4, #1
    b       Lmha_bwd_worker_p2_ds_lp

    // Pass 3: dQ_i = sum_j dS[j] * K_j, dK_j += dS[j] * Q_i
Lmha_bwd_worker_p3_qk:
    ldur    x12, [x20, #-32]
    mul     x9, x21, x12
    ldur    x22, [x20, #-88]
    add     x22, x22, x9                // x22 = dq_i
    ldur    x24, [x20, #-56]
    add     x24, x24, x9                // x24 = q_i

    // Zero dq_i
    ldr     x3, [x10, #88]
    lsl     x3, x3, #2
    KZERO   v0, v16
    mov     w9, #0
Lmha_bwd_worker_z_dq:
    cmp     x9, x3
    b.hs    Lmha_bwd_worker_p3_start
    add     x12, x22, x9
    stp     q0, q16, [x12]
    add     x9, x9, #32
    b       Lmha_bwd_worker_z_dq

Lmha_bwd_worker_p3_start:
    ldur    x19, [x20, #-64]            // k_j
    ldur    x5, [x20, #-96]             // dk_j
    mov     w4, #0                      // j = 0
Lmha_bwd_worker_p3_lp:
    cmp     x4, x21
    b.hi    Lmha_bwd_worker_i_next
    ldr     s0, [x23, x4, lsl #2]       // dS[j]
    mov     x0, x22                     // dq_i
    mov     x1, x19                     // k_j
    ldr     x2, [x10, #88]              // hd
    CALL    saxpy_8w

    ldr     s0, [x23, x4, lsl #2]       // dS[j]
    mov     x0, x5                      // dk_j
    mov     x1, x24                     // q_i
    ldr     x2, [x10, #88]              // hd
    CALL    saxpy_8w

    ldur    x12, [x20, #-32]
    add     x19, x19, x12
    add     x5, x5, x12
    add     x4, x4, #1
    b       Lmha_bwd_worker_p3_lp

Lmha_bwd_worker_i_next:
    ldur    x9, [x20, #-112]
    add     x9, x9, #1
    stur    x9, [x20, #-112]
    b       Lmha_bwd_worker_i_lp

Lmha_bwd_worker_bh_next:
    ldur    x9, [x20, #-16]
    add     x9, x9, #1
    stur    x9, [x20, #-16]
    b       Lmha_bwd_worker_bh_lp

Lmha_bwd_worker_done:
    mov     sp, x20
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// 5. SwiGLU FORWARD & BACKWARD (overflow-free, cancellation-free)
// ============================================================================

// void tp_swiglu_fwd(float *act, const float *gate, const float *up, uint64 n)
// x0=act, x1=gate, x2=up, x3=n (multiple of 8)
tp_swiglu_fwd:
    sub     sp, sp, #32
    stp     x0, x1, [sp, #0]
    stp     x2, x3, [sp, #16]
    ADRG    x0, swiglu_fwd_worker
    mov     x1, sp
    CALL    tp_run
    add     sp, sp, #32
    RET

swiglu_fwd_worker:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24

    ldr     x4, [x2, #0]                // act
    ldr     x5, [x2, #8]                // gate
    ldr     x10, [x2, #16]              // up
    ldr     x3, [x2, #24]
    lsr     x3, x3, #3                  // n_blocks = n / 8

    mul     x9, x3, x0
    udiv    x9, x9, x1
    lsl     x9, x9, #5                  // off0 = b0 * 32
    mov     x21, x9

    add     x9, x0, #1
    mul     x9, x9, x3
    udiv    x9, x9, x1
    lsl     x9, x9, #5                  // off1 = b1 * 32
    mov     x22, x9

    KBCASTG v8, v24, ki_abs_mask
    KBCASTG v9, v25, ki_sign_mask
    KBCASTG v10, v26, kf_one

Lswiglu_fwd_worker_lp:
    cmp     x21, x22
    b.hs    Lswiglu_fwd_worker_done
    add     x12, x5, x21
    ldp     q6, q22, [x12]              // g = gate
    add     x12, x10, x21
    ldp     q7, q23, [x12]              // u = up
    and     v0.16b, v6.16b, v8.16b      // |g|
    and     v16.16b, v22.16b, v24.16b
    eor     v0.16b, v0.16b, v9.16b      // -|g|
    eor     v16.16b, v16.16b, v25.16b
    CALL    fast_expf_avx2              // ymm0 = e = exp(-|g|) (preserves ymm6..ymm15!)
    // vblendvps ymm1, ymm10, ymm0, ymm6: num = (sign(g)) ? e : 1.0
    cmlt    v1.4s, v6.4s, #0
    cmlt    v17.4s, v22.4s, #0
    bsl     v1.16b, v0.16b, v10.16b
    bsl     v17.16b, v16.16b, v26.16b
    fadd    v0.4s, v0.4s, v10.4s        // 1.0 + e
    fadd    v16.4s, v16.4s, v26.4s
    fmul    v1.4s, v1.4s, v6.4s         // g * num
    fmul    v17.4s, v17.4s, v22.4s
    fdiv    v1.4s, v1.4s, v0.4s         // silu(g)
    fdiv    v17.4s, v17.4s, v16.4s
    fmul    v1.4s, v1.4s, v7.4s         // silu(g) * u
    fmul    v17.4s, v17.4s, v23.4s
    add     x12, x4, x21
    stp     q1, q17, [x12]
    add     x21, x21, #32
    b       Lswiglu_fwd_worker_lp
Lswiglu_fwd_worker_done:
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x19
    RET

// void tp_swiglu_bwd(float *d_gate, float *d_up, const float *d_act,
//                    const float *gate, const float *up, uint64 n)
// x0=d_gate, x1=d_up, x2=d_act, x3=gate, x4=up, x5=n (multiple of 8)
tp_swiglu_bwd:
    sub     sp, sp, #48
    stp     x0, x1, [sp, #0]
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    ADRG    x0, swiglu_bwd_worker
    mov     x1, sp
    CALL    tp_run
    add     sp, sp, #48
    RET

swiglu_bwd_worker:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24

    ldr     x4, [x2, #0]                // d_gate
    ldr     x5, [x2, #8]                // d_up
    ldr     x10, [x2, #16]              // d_act
    ldr     x23, [x2, #24]              // gate
    ldr     x24, [x2, #32]              // up
    ldr     x3, [x2, #40]
    lsr     x3, x3, #3                  // n / 8

    mul     x9, x3, x0
    udiv    x9, x9, x1
    lsl     x9, x9, #5
    mov     x21, x9                     // off0

    add     x9, x0, #1
    mul     x9, x9, x3
    udiv    x9, x9, x1
    lsl     x9, x9, #5
    mov     x22, x9                     // off1

    KBCASTG v8, v24, ki_abs_mask
    KBCASTG v9, v25, ki_sign_mask
    KBCASTG v10, v26, kf_one

Lswiglu_bwd_worker_lp:
    cmp     x21, x22
    b.hs    Lswiglu_bwd_worker_done
    add     x12, x23, x21
    ldp     q6, q22, [x12]              // g
    add     x12, x24, x21
    ldp     q7, q23, [x12]              // u
    add     x12, x10, x21
    ldp     q11, q27, [x12]             // d_act

    and     v0.16b, v6.16b, v8.16b      // |g|
    and     v16.16b, v22.16b, v24.16b
    eor     v0.16b, v0.16b, v9.16b      // -|g|
    eor     v16.16b, v16.16b, v25.16b
    CALL    fast_expf_avx2              // ymm0 = e = exp(-|g|)

    fadd    v1.4s, v0.4s, v10.4s        // 1 + e
    fadd    v17.4s, v16.4s, v26.4s
    fdiv    v1.4s, v10.4s, v1.4s        // inv = 1 / (1 + e)
    fdiv    v17.4s, v26.4s, v17.4s

    // sig = (sign(g) ? e : 1.0) * inv      (vblendvps ymm2, ymm10, ymm0, ymm6)
    cmlt    v2.4s, v6.4s, #0
    cmlt    v18.4s, v22.4s, #0
    bsl     v2.16b, v0.16b, v10.16b
    bsl     v18.16b, v16.16b, v26.16b
    fmul    v2.4s, v2.4s, v1.4s         // ymm2 = sig
    fmul    v18.4s, v18.4s, v17.4s

    // oms = 1 - sig = (sign(g) ? 1.0 : e) * inv   (vblendvps ymm3, ymm0, ymm10, ymm6)
    cmlt    v3.4s, v6.4s, #0
    cmlt    v19.4s, v22.4s, #0
    bsl     v3.16b, v10.16b, v0.16b
    bsl     v19.16b, v26.16b, v16.16b
    fmul    v3.4s, v3.4s, v1.4s         // ymm3 = 1 - sig
    fmul    v19.4s, v19.4s, v17.4s

    // d_up = d_act * g * sig
    fmul    v4.4s, v6.4s, v2.4s         // silu(g) = g * sig
    fmul    v20.4s, v22.4s, v18.4s
    fmul    v4.4s, v4.4s, v11.4s        // d_act * silu(g)
    fmul    v20.4s, v20.4s, v27.4s
    add     x12, x5, x21
    stp     q4, q20, [x12]

    // d_gate = d_act * u * sig * (1.0 + g * oms)
    // vfmadd213ps ymm3, ymm6, ymm10: ymm3 = g * ymm3 + 1.0 (fused; via dead ymm5)
    mov     v5.16b, v10.16b
    fmla    v5.4s, v6.4s, v3.4s
    mov     v3.16b, v5.16b
    mov     v21.16b, v26.16b
    fmla    v21.4s, v22.4s, v19.4s
    mov     v19.16b, v21.16b
    fmul    v3.4s, v3.4s, v2.4s         // d_silu = sig * (1 + g*(1-sig))
    fmul    v19.4s, v19.4s, v18.4s
    fmul    v3.4s, v3.4s, v7.4s         // u * d_silu
    fmul    v19.4s, v19.4s, v23.4s
    fmul    v3.4s, v3.4s, v11.4s        // d_act * u * d_silu
    fmul    v19.4s, v19.4s, v27.4s
    add     x12, x4, x21
    stp     q3, q19, [x12]

    add     x21, x21, #32
    b       Lswiglu_bwd_worker_lp
Lswiglu_bwd_worker_done:
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x19
    RET

// ============================================================================
// 6. CROSS-ENTROPY LOSS FORWARD + BACKWARD (parallel & deterministic)
// ============================================================================

// float tp_cross_entropy_fwd_bwd(float *logits_inout, float *losses_out,
//                                const uint32 *targets, uint64 N, uint64 V,
//                                uint64 write_dlogits) -> s0 (mean loss f32)
// x0=logits, x1=losses, x2=targets, x3=N, x4=V, x5=write_dlogits
tp_cross_entropy_fwd_bwd:
    PUSH    x19
    PUSH    x21
    sub     sp, sp, #48                 // 48B job
    stp     x0, x1, [sp, #0]            // logits, losses
    stp     x2, x3, [sp, #16]           // targets, N
    stp     x4, x5, [sp, #32]           // V, write_dlogits

    mov     x19, x1                     // losses_out
    mov     x21, x3                     // N

    ADRG    x0, ce_worker
    mov     x1, sp
    CALL    tp_run

    // Deterministic sequential FP64 mean over losses_out[0..N-1]
    movi    d0, #0
    mov     w3, #0
Ltp_cross_entropy_fwd_bwd_sum_lp:
    cmp     x3, x21
    b.hs    Ltp_cross_entropy_fwd_bwd_sum_done
    ldr     s1, [x19, x3, lsl #2]
    fcvt    d1, s1
    fadd    d0, d0, d1
    add     x3, x3, #1
    b       Ltp_cross_entropy_fwd_bwd_sum_lp
Ltp_cross_entropy_fwd_bwd_sum_done:
    scvtf   d1, x21
    fdiv    d0, d0, d1
    fcvt    s0, d0

    add     sp, sp, #48
    POP     x21
    POP     x19
    RET

ce_worker:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #48
    // [sp + 0]  = job
    // [sp + 8]  = V_bytes
    // [sp + 16] = inv_N (f32)
    // [sp + 24] = target_logit (f32)
    // [sp + 28] = target_id (u32)
    // [sp + 32] = saved max (f32), [sp + 36] = saved sum_exp (f32)
    str     x2, [sp, #0]
    mov     x20, x2

    ldr     x10, [x20, #24]             // N
    ldr     x11, [x20, #32]             // V

    mul     x9, x10, x0
    udiv    x9, x9, x1
    mov     x21, x9                     // n0

    add     x9, x0, #1
    mul     x9, x9, x10
    udiv    x9, x9, x1
    mov     x22, x9                     // n1

    lsl     x9, x11, #2
    str     x9, [sp, #8]                // V_bytes

    scvtf   s0, x10
    ADRG    x12, kf_one
    ldr     s1, [x12]
    fdiv    s1, s1, s0
    str     s1, [sp, #16]               // inv_N = 1.0f / N

Lce_worker_tok_lp:
    cmp     x21, x22
    b.hs    Lce_worker_done
    ldr     x20, [sp, #0]
    ldr     x23, [x20, #32]             // V
    ldr     x12, [sp, #8]
    mul     x9, x21, x12                // n * V * 4
    ldr     x24, [x20, #0]
    add     x24, x24, x9                // row = &logits[n, 0]

    // Save target_id and target_logit before overwriting row
    ldr     x9, [x20, #16]
    ldr     w9, [x9, x21, lsl #2]       // target_id
    str     w9, [sp, #28]
    ldr     s0, [x24, x9, lsl #2]
    str     s0, [sp, #24]               // target_logit

    // Pass 1: max logit -> s6 (preserved across fast_expf_avx2!)
    ldr     s6, [x24]
    mov     x3, #1
Lce_worker_max_lp:
    cmp     x3, x23
    b.hs    Lce_worker_max_done
    ldr     s1, [x24, x3, lsl #2]       // memory operand via dead xmm1
    fcmp    s6, s1                      // vmaxss: (s6 > s1) ? s6 : s1
    fcsel   s6, s6, s1, gt
    add     x3, x3, #1
    b       Lce_worker_max_lp
Lce_worker_max_done:
    KBCAST  v6, v22
    KZERO   v7, v23                     // sum_exp accumulator
    mov     w3, #0
Lce_worker_exp8_lp:
    add     x9, x3, #8
    cmp     x9, x23
    b.hi    Lce_worker_exp_red
    add     x12, x24, x3, lsl #2
    ldp     q0, q16, [x12]
    fsub    v0.4s, v0.4s, v6.4s
    fsub    v16.4s, v16.4s, v22.4s
    CALL    fast_expf_avx2
    add     x12, x24, x3, lsl #2
    stp     q0, q16, [x12]
    fadd    v7.4s, v7.4s, v0.4s
    fadd    v23.4s, v23.4s, v16.4s
    add     x3, x3, #8
    b       Lce_worker_exp8_lp
Lce_worker_exp_red:
    KHSUM8  v7, v23, v8
Lce_worker_exp1_lp:
    cmp     x3, x23
    b.hs    Lce_worker_exp_done
    ldr     s0, [x24, x3, lsl #2]
    fsub    s0, s0, s6
    CALL    fast_expf_scalar
    str     s0, [x24, x3, lsl #2]
    fadd    s7, s7, s0
    add     x3, x3, #1
    b       Lce_worker_exp1_lp
Lce_worker_exp_done:
    // loss_n = max_val + log_f64(sum_exp) - target_logit
    // Save max_val (s6) and sum_exp (s7) across log_f64 (clobbers v0..v4, x9, x3, x2)
    fcvt    d0, s7
    str     s6, [sp, #32]               // save max
    str     s7, [sp, #36]               // save sum_exp
    CALL    log_f64                     // d0 = ln(sum_exp) in f64
    ldr     s1, [sp, #32]
    fcvt    d1, s1                      // max in f64
    fadd    d0, d0, d1
    ldr     s1, [sp, #24]
    fcvt    d1, s1                      // target_logit in f64
    fsub    d0, d0, d1                  // loss_n in f64
    fcvt    s0, d0
    ldr     x20, [sp, #0]
    ldr     x9, [x20, #8]
    str     s0, [x9, x21, lsl #2]       // losses_out[n]

    // Write d_logits = (p - y) / N if requested
    ldr     x12, [x20, #40]
    cbz     x12, Lce_worker_tok_next

    ldr     s1, [sp, #16]               // inv_N
    ldr     s2, [sp, #36]               // sum_exp (memory operand via ymm2, set next)
    fdiv    s0, s1, s2                  // scale = inv_N / sum_exp
    mov     v2.16b, v0.16b
    KBCAST  v2, v18
    mov     w3, #0
Lce_worker_sc8_lp:
    add     x9, x3, #8
    cmp     x9, x23
    b.hi    Lce_worker_sc1_lp
    add     x12, x24, x3, lsl #2
    ldp     q0, q16, [x12]
    fmul    v0.4s, v0.4s, v2.4s
    fmul    v16.4s, v16.4s, v18.4s
    stp     q0, q16, [x12]
    add     x3, x3, #8
    b       Lce_worker_sc8_lp
Lce_worker_sc1_lp:
    cmp     x3, x23
    b.hs    Lce_worker_sub_tgt
    ldr     s0, [x24, x3, lsl #2]
    fmul    s0, s0, s2
    str     s0, [x24, x3, lsl #2]
    add     x3, x3, #1
    b       Lce_worker_sc1_lp
Lce_worker_sub_tgt:
    ldr     w9, [sp, #28]               // target_id
    ldr     s0, [x24, x9, lsl #2]
    ldr     s1, [sp, #16]
    fsub    s0, s0, s1                  // -= inv_N
    str     s0, [x24, x9, lsl #2]

Lce_worker_tok_next:
    add     x21, x21, #1
    b       Lce_worker_tok_lp
Lce_worker_done:
    add     sp, sp, #48
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// 7. GLOBAL GRADIENT L2 NORM, SCALE, AND ADAMW OPTIMIZER
// ============================================================================

// float tp_grad_norm(const float *grads, uint64 n_params) -> s0 (L2 norm f32)
// Accumulates sum-of-squares in FP64 per thread -> precision ~1e-15,
// immune to float32 reduction drift across thread counts!
tp_grad_norm:
    sub     sp, sp, #16
    stp     x0, x1, [sp, #0]            // grads, n_params
    ADRG    x0, grad_norm_worker
    mov     x1, sp
    CALL    tp_run

    CALL    tp_get_threads
    mov     x3, x9
    ADRG    x0, gn_partials
    movi    d0, #0
    mov     w9, #0
Ltp_grad_norm_red:
    cmp     x9, x3
    b.hs    Ltp_grad_norm_sqrt
    lsl     x2, x9, #6                  // tid * 64B cache line
    ldr     d1, [x0, x2]
    fadd    d0, d0, d1
    add     x9, x9, #1
    b       Ltp_grad_norm_red
Ltp_grad_norm_sqrt:
    fsqrt   d0, d0
    fcvt    s0, d0
    add     sp, sp, #16
    RET

grad_norm_worker:
    ldr     x4, [x2, #0]                // grads
    ldr     x5, [x2, #8]                // n_params

    mul     x9, x5, x0
    udiv    x9, x9, x1
    mov     x10, x9                     // i0

    add     x9, x0, #1
    mul     x9, x9, x5
    udiv    x9, x9, x1
    mov     x11, x9                     // i1

    KZERO   v0, v16                     // 4x f64 sum
    KZERO   v1, v17                     // 4x f64 sum
Lgrad_norm_worker_lp8:
    add     x3, x10, #8
    cmp     x3, x11
    b.hi    Lgrad_norm_worker_red_v
    add     x12, x4, x10, lsl #2
    ldr     q2, [x12]                   // vcvtps2pd ymm2, [p]
    fcvtl2  v18.2d, v2.4s
    fcvtl   v2.2d, v2.2s
    ldr     q3, [x12, #16]              // vcvtps2pd ymm3, [p + 16]
    fcvtl2  v19.2d, v3.4s
    fcvtl   v3.2d, v3.2s
    fmla    v0.2d, v2.2d, v2.2d
    fmla    v16.2d, v18.2d, v18.2d
    fmla    v1.2d, v3.2d, v3.2d
    fmla    v17.2d, v19.2d, v19.2d
    add     x10, x10, #8
    b       Lgrad_norm_worker_lp8
Lgrad_norm_worker_red_v:
    fadd    v0.2d, v0.2d, v1.2d         // vaddpd ymm0, ymm0, ymm1
    fadd    v16.2d, v16.2d, v17.2d
    mov     v1.16b, v16.16b             // vextractf128 xmm1, ymm0, 1
    fadd    v0.2d, v0.2d, v1.2d
    faddp   d0, v0.2d                   // vhaddpd
Lgrad_norm_worker_lp1:
    cmp     x10, x11
    b.hs    Lgrad_norm_worker_store
    ldr     s1, [x4, x10, lsl #2]
    fcvt    d1, s1
    fmadd   d0, d1, d1, d0
    add     x10, x10, #1
    b       Lgrad_norm_worker_lp1
Lgrad_norm_worker_store:
    ADRG    x9, gn_partials
    lsl     x0, x0, #6
    str     d0, [x9, x0]
    RET

// void tp_vec_scale(float *x, uint64 n, float scale)
// x0=x, x1=n, s0=scale
tp_vec_scale:
    sub     sp, sp, #32
    stp     x0, x1, [sp, #0]
    str     s0, [sp, #16]
    ADRG    x0, vec_scale_worker
    mov     x1, sp
    CALL    tp_run
    add     sp, sp, #32
    RET

vec_scale_worker:
    ldr     x4, [x2, #0]
    ldr     x5, [x2, #8]
    add     x12, x2, #16
    ld1r    {v2.4s}, [x12]
    mov     v18.16b, v2.16b

    mul     x9, x5, x0
    udiv    x9, x9, x1
    mov     x10, x9

    add     x9, x0, #1
    mul     x9, x9, x5
    udiv    x9, x9, x1
    mov     x11, x9

Lvec_scale_worker_lp8:
    add     x3, x10, #8
    cmp     x3, x11
    b.hi    Lvec_scale_worker_lp1
    add     x12, x4, x10, lsl #2
    ldp     q0, q16, [x12]
    fmul    v0.4s, v0.4s, v2.4s
    fmul    v16.4s, v16.4s, v18.4s
    stp     q0, q16, [x12]
    add     x10, x10, #8
    b       Lvec_scale_worker_lp8
Lvec_scale_worker_lp1:
    cmp     x10, x11
    b.hs    Lvec_scale_worker_done
    ldr     s0, [x4, x10, lsl #2]
    fmul    s0, s0, s2
    str     s0, [x4, x10, lsl #2]
    add     x10, x10, #1
    b       Lvec_scale_worker_lp1
Lvec_scale_worker_done:
    RET

// void tp_adamw_range(float *p, const float *g, float *m, float *v, uint64 n,
//                     float lr, float wd, float inv_bc1, float inv_bc2)
// x0=p, x1=g, x2=m, x3=v, x4=n, s0=lr, s1=wd, s2=inv_bc1, s3=inv_bc2
tp_adamw_range:
    sub     sp, sp, #64
    stp     x0, x1, [sp, #0]            // p, g
    stp     x2, x3, [sp, #16]           // m, v
    str     x4, [sp, #32]               // n
    // Precompute decay_mult = 1.0f - lr * wd, step_size = lr * inv_bc1
    fmul    s4, s0, s1                  // lr * wd
    ADRG    x12, kf_one
    ldr     s5, [x12]
    fsub    s5, s5, s4                  // decay_mult = 1.0 - lr * wd
    fmul    s6, s0, s2                  // step_size = lr * inv_bc1
    str     s5, [sp, #40]               // decay_mult
    str     s6, [sp, #44]               // step_size
    str     s3, [sp, #48]               // inv_bc2
    ADRG    x0, adamw_worker
    mov     x1, sp
    CALL    tp_run
    add     sp, sp, #64
    RET

adamw_worker:
    PUSH    x19
    PUSH    x21
    PUSH    x22

    ldr     x4, [x2, #0]                // p
    ldr     x5, [x2, #8]                // g
    ldr     x10, [x2, #16]              // m
    ldr     x11, [x2, #24]              // v
    ldr     x19, [x2, #32]              // n

    add     x12, x2, #40
    ld1r    {v8.4s}, [x12]              // decay_mult = 1 - lr*wd
    mov     v24.16b, v8.16b
    add     x12, x2, #44
    ld1r    {v9.4s}, [x12]              // step_size = lr * inv_bc1
    mov     v25.16b, v9.16b
    add     x12, x2, #48
    ld1r    {v10.4s}, [x12]             // inv_bc2
    mov     v26.16b, v10.16b
    KBCASTG v11, v27, kf_beta1          // 0.9
    KBCASTG v12, v28, kf_1mb1           // 0.1
    KBCASTG v13, v29, kf_beta2          // 0.999
    KBCASTG v14, v30, kf_1mb2           // 0.001
    KBCASTG v15, v31, kf_adam_eps       // 1e-8

    mul     x9, x19, x0
    udiv    x9, x9, x1
    mov     x21, x9                     // i0

    add     x9, x0, #1
    mul     x9, x9, x19
    udiv    x9, x9, x1
    mov     x22, x9                     // i1

Ladamw_worker_lp8:
    add     x3, x21, #8
    cmp     x3, x22
    b.hi    Ladamw_worker_lp1
    add     x12, x4, x21, lsl #2
    add     x13, x5, x21, lsl #2
    add     x15, x10, x21, lsl #2
    add     x16, x11, x21, lsl #2
    ldp     q0, q16, [x12]              // p
    ldp     q1, q17, [x13]              // g
    ldp     q2, q18, [x15]              // m
    ldp     q3, q19, [x16]              // v

    // p *= decay_mult
    fmul    v0.4s, v0.4s, v8.4s
    fmul    v16.4s, v16.4s, v24.4s
    // m = beta1 * m + (1 - beta1) * g
    fmul    v2.4s, v2.4s, v11.4s
    fmul    v18.4s, v18.4s, v27.4s
    fmla    v2.4s, v12.4s, v1.4s
    fmla    v18.4s, v28.4s, v17.4s
    stp     q2, q18, [x15]
    // v = beta2 * v + (1 - beta2) * g * g
    fmul    v4.4s, v1.4s, v1.4s         // g^2
    fmul    v20.4s, v17.4s, v17.4s
    fmul    v3.4s, v3.4s, v13.4s
    fmul    v19.4s, v19.4s, v29.4s
    fmla    v3.4s, v14.4s, v4.4s
    fmla    v19.4s, v30.4s, v20.4s
    stp     q3, q19, [x16]
    // denom = sqrt(v * inv_bc2) + eps
    fmul    v5.4s, v3.4s, v10.4s
    fmul    v21.4s, v19.4s, v26.4s
    fsqrt   v5.4s, v5.4s
    fsqrt   v21.4s, v21.4s
    fadd    v5.4s, v5.4s, v15.4s
    fadd    v21.4s, v21.4s, v31.4s
    // p -= step_size * (m / denom)
    fdiv    v6.4s, v2.4s, v5.4s
    fdiv    v22.4s, v18.4s, v21.4s
    fmls    v0.4s, v9.4s, v6.4s
    fmls    v16.4s, v25.4s, v22.4s
    stp     q0, q16, [x12]

    add     x21, x21, #8
    b       Ladamw_worker_lp8

Ladamw_worker_lp1:
    cmp     x21, x22
    b.hs    Ladamw_worker_done
    ldr     s0, [x4, x21, lsl #2]
    ldr     s1, [x5, x21, lsl #2]
    ldr     s2, [x10, x21, lsl #2]
    ldr     s3, [x11, x21, lsl #2]

    fmul    s0, s0, s8
    fmul    s2, s2, s11
    fmadd   s2, s12, s1, s2             // vfmadd231ss xmm2, xmm12, xmm1
    str     s2, [x10, x21, lsl #2]
    fmul    s4, s1, s1
    fmul    s3, s3, s13
    fmadd   s3, s14, s4, s3             // vfmadd231ss xmm3, xmm14, xmm4
    str     s3, [x11, x21, lsl #2]
    fmul    s5, s3, s10
    fsqrt   s5, s5
    fadd    s5, s5, s15
    fdiv    s6, s2, s5
    fmsub   s0, s9, s6, s0              // vfnmadd231ss xmm0, xmm9, xmm6 (s0 - s9*s6)
    str     s0, [x4, x21, lsl #2]

    add     x21, x21, #1
    b       Ladamw_worker_lp1
Ladamw_worker_done:
    POP     x22
    POP     x21
    POP     x19
    RET

// ============================================================================
// 8. PRNG (xorshift64*), BOX-MULLER INIT, AND COSINE LR SCHEDULE
// ============================================================================

// uint64 rng_next_u64(uint64 *state) -> x9      x0=state. Clobbers x2.
rng_next_u64:
    ldr     x9, [x0]
    lsr     x2, x9, #12
    eor     x9, x9, x2
    lsl     x2, x9, #25
    eor     x9, x9, x2
    lsr     x2, x9, #27
    eor     x9, x9, x2
    str     x9, [x0]
    MOVQ    x2, 0x2545F4914F6CDD1D
    mul     x9, x9, x2                  // low 64 bits (imul rax, rdx)
    RET

// void init_normal_f32(float *dst, uint64 n, float std, uint64 *rng_state)
// x0=dst, x1=n, s0=std, x2=rng_state
init_normal_f32:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    PUSH    x23
    sub     sp, sp, #16
    mov     x21, x0                     // dst
    mov     x22, x1                     // n
    mov     x23, x2                     // rng_state
    fcvt    d0, s0
    str     d0, [sp, #0]                // std (f64)
    mov     w19, #0                     // i = 0
Linit_normal_f32_lp:
    cmp     x19, x22
    b.hs    Linit_normal_f32_done

    // u1 = ((rng() >> 11) + 1) * 2^-53  in (0, 1]
    mov     x0, x23
    CALL    rng_next_u64
    lsr     x9, x9, #11
    add     x9, x9, #1
    scvtf   d0, x9
    ADRG    x12, kd_inv_2p53
    ldr     d1, [x12]
    fmul    d0, d0, d1
    CALL    log_f64                     // ln(u1) <= 0
    ADRG    x12, kd_neg2
    ldr     d1, [x12]
    fmul    d0, d0, d1                  // -2 * ln(u1) >= 0
    fsqrt   d0, d0                      // r
    ldr     d1, [sp, #0]
    fmul    d0, d0, d1                  // r * std
    str     d0, [sp, #8]                // save r*std

    // u2 = (rng() >> 11) * 2^-53  in [0, 1)
    mov     x0, x23
    CALL    rng_next_u64
    lsr     x9, x9, #11
    scvtf   d0, x9
    ADRG    x12, kd_inv_2p53
    ldr     d1, [x12]
    fmul    d0, d0, d1
    ADRG    x12, kd_2pi
    ldr     d1, [x12]
    fmul    d0, d0, d1                  // angle = 2*pi*u2
    CALL    fast_sincos_f64             // d0=sin, d1=cos

    ldr     d2, [sp, #8]                // r * std
    fmul    d1, d1, d2                  // z0 = r * std * cos
    fcvt    s1, d1
    str     s1, [x21, x19, lsl #2]
    add     x19, x19, #1
    cmp     x19, x22
    b.hs    Linit_normal_f32_done

    fmul    d0, d0, d2                  // z1 = r * std * sin
    fcvt    s0, d0
    str     s0, [x21, x19, lsl #2]
    add     x19, x19, #1
    b       Linit_normal_f32_lp
Linit_normal_f32_done:
    add     sp, sp, #16
    POP     x23
    POP     x22
    POP     x21
    POP     x19
    RET

// void init_ones_f32(float *dst, uint64 n)     x0=dst, x1=n
init_ones_f32:
    KBCASTG v0, v16, kf_one
    mov     w9, #0
Linit_ones_f32_lp8:
    add     x3, x9, #8
    cmp     x3, x1
    b.hi    Linit_ones_f32_lp1
    add     x12, x0, x9, lsl #2
    stp     q0, q16, [x12]
    add     x9, x9, #8
    b       Linit_ones_f32_lp8
Linit_ones_f32_lp1:
    cmp     x9, x1
    b.hs    Linit_ones_f32_done
    str     s0, [x0, x9, lsl #2]
    add     x9, x9, #1
    b       Linit_ones_f32_lp1
Linit_ones_f32_done:
    RET

// float compute_lr(uint64 step, uint64 total_steps, uint64 warmup_steps, float max_lr)
// x0=step, x1=total_steps, x2=warmup_steps, s0=max_lr -> s0=lr
compute_lr:
    sub     sp, sp, #16
    fcvt    d0, s0
    str     d0, [sp, #0]                // max_lr (f64)

    // Linear warmup: if warmup_steps > 0 && step < warmup_steps:
    //   lr = max_lr * (step + 1) / warmup_steps
    cbz     x2, Lcompute_lr_cosine
    cmp     x0, x2
    b.hs    Lcompute_lr_cosine
    add     x9, x0, #1
    scvtf   d1, x9
    scvtf   d2, x2
    fdiv    d1, d1, d2
    fmul    d0, d0, d1
    fcvt    s0, d0
    add     sp, sp, #16
    RET

Lcompute_lr_cosine:
    // If total_steps <= warmup_steps || total_steps <= 1: return max_lr
    cmp     x1, x2
    b.ls    Lcompute_lr_ret_max
    cmp     x1, #1
    b.ls    Lcompute_lr_ret_max

    // progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
    sub     x9, x0, x2                  // step - warmup
    sub     x3, x1, x2                  // decay_steps = total - warmup
    scvtf   d0, x9
    scvtf   d1, x3
    fdiv    d0, d0, d1
    ADRG    x12, kd_one
    ldr     d1, [x12]
    fcmp    d0, d1                      // vminsd: (d0 < 1.0) ? d0 : 1.0
    fcsel   d0, d0, d1, mi
    ADRG    x12, kd_pi
    ldr     d1, [x12]
    fmul    d0, d0, d1                  // pi * progress
    CALL    fast_sincos_f64             // d1 = cos(pi * progress)

    // coeff = 0.5 * (1.0 + cos)
    ADRG    x12, kd_one
    ldr     d2, [x12]
    fadd    d1, d1, d2
    ADRG    x12, kd_half
    ldr     d2, [x12]
    fmul    d1, d1, d2
    // lr = min_lr + (max_lr - min_lr) * coeff  (with min_lr = 0.1 * max_lr)
    //    = max_lr * (0.1 + 0.9 * coeff)
    ADRG    x12, kd_0p9
    ldr     d2, [x12]
    fmul    d1, d1, d2
    ADRG    x12, kd_0p1
    ldr     d2, [x12]
    fadd    d1, d1, d2
    ldr     d2, [sp, #0]
    fmul    d0, d1, d2
    fcvt    s0, d0
    add     sp, sp, #16
    RET

Lcompute_lr_ret_max:
    ldr     d0, [sp, #0]
    fcvt    s0, d0
    add     sp, sp, #16
    RET

// ============================================================================
// RODATA & BSS  (bit patterns taken from the NASM encoding of the original)
// ============================================================================
    .section __TEXT,__const
    .p2align 4
kf_one:       .long 0x3f800000          // 1.0
kf_beta1:     .long 0x3f666666          // 0.9
kf_1mb1:      .long 0x3dcccccd          // 0.1
kf_beta2:     .long 0x3f7fbe77          // 0.999
kf_1mb2:      .long 0x3a83126f          // 0.001
kf_adam_eps:  .long 0x322bcc77          // 1.0e-8
ki_abs_mask:  .long 0x7FFFFFFF
ki_sign_mask: .long 0x80000000

    .p2align 4
kd_one:       .quad 0x3ff0000000000000  // 1.0
kd_half:      .quad 0x3fe0000000000000  // 0.5
kd_0p1:       .quad 0x3fb999999999999a  // 0.1
kd_0p9:       .quad 0x3feccccccccccccd  // 0.9
kd_neg2:      .quad 0xc000000000000000  // -2.0
kd_pi:        .quad 0x400921fb54442d18  // pi
kd_2pi:       .quad 0x401921fb54442d18  // 2*pi
kd_inv_2p53:  .quad 0x3ca0000000000000  // 2^-53

    BSS gn_partials, MAX_THREADS * 64, 6
