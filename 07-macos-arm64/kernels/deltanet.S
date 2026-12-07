// ============================================================================
// deltanet.S — NEON kernels of the Qwen3.5 layers (port of the QWEN35 part of
// shared/math.asm, same operation order):
//
//   _sigmoid_mul(float *dst, const float *gate, u64 n)   dst *= sigmoid(gate)
//   _scale_f32(float *x, u64 n, float alpha)              x *= alpha
//   _l2norm(float *x, u64 n)       x *= 1 / sqrt(sum(x^2) + 1e-6)
//   _conv4_step(float *x, float *state, const float *w, u64 n)
//        causal depthwise conv, kernel 4, no activation:
//        y = ((h0*w0 + h1*w1) + h2*w2) + x*w3, state [3][n] <- [h1, h2, x]
//   _deltanet_head(float *S, const float *q, const float *k, const float *v,
//                  float *o, float dec /*s0*/, float beta /*s1*/)
//        one Gated DeltaNet step of one head, Dk = Dv = 128, S [key][value]:
//        kv = S^T k ; delta = (v - dec*kv) * beta ; S' = dec*S + k (x) delta ;
//        o = S'^T q
// n % 4 == 0 everywhere.
// ============================================================================

#include "macros.h"

    .text

// dst *= sigmoid(g): e = exp(-|g|), num = (g < 0) ? e : 1, dst * num / (1 + e)
FUNC(sigmoid_mul)
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    fmov    v1.4s, #1.0
1:  cbz     x2, 2f
    ldr     q2, [x1], #16               // g
    fabs    v0.4s, v2.4s
    fneg    v0.4s, v0.4s
    bl      _fast_expf_x4               // e
    cmlt    v4.4s, v2.4s, #0
    bsl     v4.16b, v0.16b, v1.16b      // num
    ldr     q3, [x0]
    fmul    v4.4s, v3.4s, v4.4s         // dst * num
    fadd    v0.4s, v0.4s, v1.4s
    fdiv    v4.4s, v4.4s, v0.4s
    str     q4, [x0], #16
    sub     x2, x2, #4
    b       1b
2:  ldp     x29, x30, [sp], #16
    ret

FUNC(scale_f32)
1:  cbz     x1, 2f
    ldr     q1, [x0]
    fmul    v1.4s, v1.4s, v0.s[0]
    str     q1, [x0], #16
    sub     x1, x1, #4
    b       1b
2:  ret

FUNC(l2norm)
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x0, x1, [sp, #16]
    mov     x2, x1
    mov     x1, x0
    bl      _dot_f32                    // sum(x^2)
    ADDR    x9, Ll2eps
    ldr     s1, [x9]
    fadd    s0, s0, s1
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    ldp     x0, x1, [sp, #16]
    ldp     x29, x30, [sp], #32
    b       _scale_f32

FUNC(conv4_step)
    lsl     x9, x3, #2                  // row bytes
    add     x10, x1, x9                 // state row 1
    add     x11, x10, x9                // state row 2
    add     x12, x2, x9                 // w row 1
    add     x13, x12, x9                // w row 2
    add     x14, x13, x9                // w row 3
    mov     x15, #0
1:  cmp     x15, x9
    b.hs    2f
    ldr     q0, [x1, x15]               // h0
    ldr     q1, [x10, x15]              // h1
    ldr     q2, [x11, x15]              // h2
    ldr     q3, [x0, x15]               // x
    ldr     q4, [x2, x15]
    fmul    v4.4s, v0.4s, v4.4s
    ldr     q5, [x12, x15]
    fmul    v5.4s, v1.4s, v5.4s
    fadd    v4.4s, v4.4s, v5.4s
    ldr     q5, [x13, x15]
    fmul    v5.4s, v2.4s, v5.4s
    fadd    v4.4s, v4.4s, v5.4s
    ldr     q5, [x14, x15]
    fmul    v5.4s, v3.4s, v5.4s
    fadd    v4.4s, v4.4s, v5.4s
    str     q1, [x1, x15]
    str     q2, [x10, x15]
    str     q3, [x11, x15]
    str     q4, [x0, x15]
    add     x15, x15, #16
    b       1b
2:  ret

// Columns in 4 quarters of 32 (S rows are 512 B; a quarter is 128 B of each
// row): pass 1 accumulates kv for the quarter's columns (v16..v23), then
// delta (v24..v31); pass 2 updates the quarter of every row and accumulates o.
// v0 = {k[i], q[i]}, v1 = {dec, beta}; scratch v2..v5 (v8..v15 untouched).
FUNC(deltanet_head)
    ins     v1.s[1], v1.s[0]            // beta
    ins     v1.s[0], v0.s[0]            // dec
    mov     x9, #0                      // quarter byte offset
1:  movi    v16.16b, #0
    movi    v17.16b, #0
    movi    v18.16b, #0
    movi    v19.16b, #0
    movi    v20.16b, #0
    movi    v21.16b, #0
    movi    v22.16b, #0
    movi    v23.16b, #0
    add     x10, x0, x9
    mov     x12, #0
2:  ldr     s0, [x2, x12, lsl #2]       // k[i]
    ld1     {v2.4s, v3.4s, v4.4s, v5.4s}, [x10]
    fmla    v16.4s, v2.4s, v0.s[0]
    fmla    v17.4s, v3.4s, v0.s[0]
    fmla    v18.4s, v4.4s, v0.s[0]
    fmla    v19.4s, v5.4s, v0.s[0]
    add     x11, x10, #64
    ld1     {v2.4s, v3.4s, v4.4s, v5.4s}, [x11]
    fmla    v20.4s, v2.4s, v0.s[0]
    fmla    v21.4s, v3.4s, v0.s[0]
    fmla    v22.4s, v4.4s, v0.s[0]
    fmla    v23.4s, v5.4s, v0.s[0]
    add     x10, x10, #512
    add     x12, x12, #1
    cmp     x12, #128
    b.lo    2b
    // delta = (v - dec*kv) * beta
    add     x11, x3, x9
    ld1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x11], #64
    ld1     {v28.4s, v29.4s, v30.4s, v31.4s}, [x11]
    fmul    v16.4s, v16.4s, v1.s[0]
    fmul    v17.4s, v17.4s, v1.s[0]
    fmul    v18.4s, v18.4s, v1.s[0]
    fmul    v19.4s, v19.4s, v1.s[0]
    fmul    v20.4s, v20.4s, v1.s[0]
    fmul    v21.4s, v21.4s, v1.s[0]
    fmul    v22.4s, v22.4s, v1.s[0]
    fmul    v23.4s, v23.4s, v1.s[0]
    fsub    v24.4s, v24.4s, v16.4s
    fsub    v25.4s, v25.4s, v17.4s
    fsub    v26.4s, v26.4s, v18.4s
    fsub    v27.4s, v27.4s, v19.4s
    fsub    v28.4s, v28.4s, v20.4s
    fsub    v29.4s, v29.4s, v21.4s
    fsub    v30.4s, v30.4s, v22.4s
    fsub    v31.4s, v31.4s, v23.4s
    fmul    v24.4s, v24.4s, v1.s[1]
    fmul    v25.4s, v25.4s, v1.s[1]
    fmul    v26.4s, v26.4s, v1.s[1]
    fmul    v27.4s, v27.4s, v1.s[1]
    fmul    v28.4s, v28.4s, v1.s[1]
    fmul    v29.4s, v29.4s, v1.s[1]
    fmul    v30.4s, v30.4s, v1.s[1]
    fmul    v31.4s, v31.4s, v1.s[1]
    movi    v16.16b, #0
    movi    v17.16b, #0
    movi    v18.16b, #0
    movi    v19.16b, #0
    movi    v20.16b, #0
    movi    v21.16b, #0
    movi    v22.16b, #0
    movi    v23.16b, #0
    // pass 2: S' = dec*S + k[i]*delta ; o += q[i]*S'
    add     x10, x0, x9
    mov     x12, #0
3:  ldr     s0, [x2, x12, lsl #2]       // k[i]
    add     x13, x1, x12, lsl #2
    ld1     {v0.s}[1], [x13]            // q[i]
    ld1     {v2.4s, v3.4s, v4.4s, v5.4s}, [x10]
    fmul    v2.4s, v2.4s, v1.s[0]
    fmul    v3.4s, v3.4s, v1.s[0]
    fmul    v4.4s, v4.4s, v1.s[0]
    fmul    v5.4s, v5.4s, v1.s[0]
    fmla    v2.4s, v24.4s, v0.s[0]
    fmla    v3.4s, v25.4s, v0.s[0]
    fmla    v4.4s, v26.4s, v0.s[0]
    fmla    v5.4s, v27.4s, v0.s[0]
    st1     {v2.4s, v3.4s, v4.4s, v5.4s}, [x10]
    fmla    v16.4s, v2.4s, v0.s[1]
    fmla    v17.4s, v3.4s, v0.s[1]
    fmla    v18.4s, v4.4s, v0.s[1]
    fmla    v19.4s, v5.4s, v0.s[1]
    add     x11, x10, #64
    ld1     {v2.4s, v3.4s, v4.4s, v5.4s}, [x11]
    fmul    v2.4s, v2.4s, v1.s[0]
    fmul    v3.4s, v3.4s, v1.s[0]
    fmul    v4.4s, v4.4s, v1.s[0]
    fmul    v5.4s, v5.4s, v1.s[0]
    fmla    v2.4s, v28.4s, v0.s[0]
    fmla    v3.4s, v29.4s, v0.s[0]
    fmla    v4.4s, v30.4s, v0.s[0]
    fmla    v5.4s, v31.4s, v0.s[0]
    st1     {v2.4s, v3.4s, v4.4s, v5.4s}, [x11]
    fmla    v20.4s, v2.4s, v0.s[1]
    fmla    v21.4s, v3.4s, v0.s[1]
    fmla    v22.4s, v4.4s, v0.s[1]
    fmla    v23.4s, v5.4s, v0.s[1]
    add     x10, x10, #512
    add     x12, x12, #1
    cmp     x12, #128
    b.lo    3b
    add     x11, x4, x9
    st1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x11], #64
    st1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x11]
    add     x9, x9, #128
    cmp     x9, #512
    b.lo    1b
    ret

    .section __TEXT,__const
    .p2align 2
Ll2eps: .float 1e-6
