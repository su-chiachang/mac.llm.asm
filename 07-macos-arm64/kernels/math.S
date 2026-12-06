// ============================================================================
// math.S — AArch64 NEON math primitives (port of shared/math.asm, zero libm)
//
// Apple arm64 ABI (AAPCS64 + Darwin): args x0..x7 / s0..s7 / d0..d7,
// scratch x9..x17 and v16..v31, x18 reserved (never touched).
//
// Internal vector helper (non-standard, preserves x0..x8 and v0..v15 except v0):
//   _fast_expf_x4    : v0.4s -> v0.4s   exp, clobbers v16..v27, x9
//
// Standard functions:
//   _fast_expf_scalar: s0 -> s0
//   _exp_f64         : d0 -> d0         (~1e-15 rel)
//   _log_f64         : d0 (>0) -> d0    (~1e-15 abs)
//   _fast_sincos_f64 : d0 -> d0 = sin, d1 = cos (~1e-15 for |x| < 1e5)
//   _fast_sincosf    : s0 -> s0 = sin, s1 = cos
//   _init_rope_freqs : (double *out, u64 head_dim, float theta)
//   _compute_rope_cs : (float *cos_out, float *sin_out, const double *inv_freq,
//                       u64 half_dim, u64 pos)
//   _rope_apply      : (float *vec, const float *cos_b, const float *sin_b,
//                       u64 n_heads, u64 head_dim)   split-half (NeoX) RoPE
//   _rmsnorm         : (float *out, const float *x, const float *w, u64 n, float eps)
//   _softmax         : (float *x, u64 n)
//   _silu_mul        : (float *gate_inout, const float *up, u64 n)
//   _vec_add         : (float *dst_inout, const float *src, u64 n)
//   _argmax_f32      : (const float *x, u64 n) -> x0
//   _sample_top_p    : (const float *logits, float *probs, u64 vocab,
//                       float temp, float topp, u64 *rng_state) -> x0 token
//
// rmsnorm / rope_apply need n % 4 == 0 (model dims); softmax, silu_mul, vec_add,
// dot_f32 and saxpy_f32 take any n >= 1 (scalar tails, e.g. attention length pos+1).
// ============================================================================

#include "macros.h"

    .text

// ----------------------------------------------------------------------------
// _fast_expf_x4: v0.4s = exp(v0.4s)
// x < -87.33654 -> 0 exactly; x clamped to 88.0 above.
// n = rint(x*log2e), r = x - n*ln2 (Cody-Waite), p = deg-7 Taylor, 2^n via
// exponent-field add (r >= 0 near the low clamp keeps the result normal).
// ----------------------------------------------------------------------------
FUNC(fast_expf_x4)
    ADDR    x9, Lexpf_k
    ld1     {v16.4s, v17.4s, v18.4s}, [x9]
    dup     v19.4s, v16.s[0]            // lo
    fcmgt   v20.4s, v19.4s, v0.4s       // zero mask: lo > x
    fmax    v21.4s, v0.4s, v19.4s
    dup     v19.4s, v16.s[1]            // hi
    fmin    v21.4s, v21.4s, v19.4s      // x clamped
    fmul    v22.4s, v21.4s, v16.s[2]    // x * log2e
    frintn  v22.4s, v22.4s              // n
    fmls    v21.4s, v22.4s, v16.s[3]    // r = x - n*ln2_hi
    fmls    v21.4s, v22.4s, v17.s[0]    // r -= n*ln2_lo
    dup     v23.4s, v18.s[2]            // c7
    dup     v24.4s, v18.s[1]            // c6
    fmla    v24.4s, v23.4s, v21.4s
    dup     v23.4s, v18.s[0]            // c5
    fmla    v23.4s, v24.4s, v21.4s
    dup     v24.4s, v17.s[3]            // c4
    fmla    v24.4s, v23.4s, v21.4s
    dup     v23.4s, v17.s[2]            // c3
    fmla    v23.4s, v24.4s, v21.4s
    dup     v24.4s, v17.s[1]            // c2
    fmla    v24.4s, v23.4s, v21.4s
    dup     v23.4s, v18.s[3]            // 1
    fmla    v23.4s, v24.4s, v21.4s      // 1 + r*(...)
    dup     v25.4s, v18.s[3]
    fmla    v25.4s, v23.4s, v21.4s      // 1 + r*(1 + r*(...))
    fcvtzs  v22.4s, v22.4s
    shl     v22.4s, v22.4s, #23
    add     v0.4s, v25.4s, v22.4s       // p * 2^n
    bic     v0.16b, v0.16b, v20.16b
    ret

FUNC(fast_expf_scalar)
    dup     v0.4s, v0.s[0]
    b       _fast_expf_x4               // lane 0 holds the result

// ----------------------------------------------------------------------------
// _exp_f64: d0 -> d0. Leaf, clobbers d16..d20, x9, x10.
// ----------------------------------------------------------------------------
FUNC(exp_f64)
    ADDR    x9, Lexp64_k
    ldp     d16, d17, [x9]              // log2e, ln2_hi
    ldr     d18, [x9, #16]              // ln2_lo
    fmul    d19, d0, d16
    frintn  d19, d19                    // n
    fmsub   d20, d19, d17, d0           // r = x - n*ln2_hi
    fmsub   d20, d19, d18, d20          // r -= n*ln2_lo
    // Horner over 1/k!, k = 13..1, then +1
    add     x10, x9, #24
    ldr     d16, [x10], #8              // 1/13!
    mov     w11, #12
1:  ldr     d17, [x10], #8
    fmadd   d16, d16, d20, d17          // c_k + r*acc
    subs    w11, w11, #1
    b.ne    1b                          // after loop acc = 1 + r/2 + ... (c_1=1)
    fmov    d17, #1.0
    fmadd   d16, d16, d20, d17          // 1 + r*acc
    fcvtzs  x10, d19
    fmov    x11, d16
    add     x11, x11, x10, lsl #52
    fmov    d0, x11
    ret

// ----------------------------------------------------------------------------
// _log_f64: d0 (> 0, normal) -> d0. Leaf, clobbers d16..d21, x9..x12.
// x = m * 2^e, m in [sqrt(1/2), sqrt(2)); s = (m-1)/(m+1);
// ln m = 2*(s + s^3/3 + ... + s^21/21)
// ----------------------------------------------------------------------------
FUNC(log_f64)
    fmov    x9, d0
    lsr     x10, x9, #52
    sub     x10, x10, #1023             // e
    and     x9, x9, #0x000FFFFFFFFFFFFF
    orr     x9, x9, #0x3FF0000000000000 // m in [1, 2)
    ADDR    x12, Llog64_sqrt2
    ldr     x11, [x12]                  // bits of sqrt(2) = 0x3FF6A09E667F3BCD
    cmp     x9, x11
    b.le    1f
    mov     x12, #0x0010000000000000
    sub     x9, x9, x12                 // m /= 2
    add     x10, x10, #1
1:  fmov    d16, x9                     // m
    fmov    d17, #1.0
    fsub    d18, d16, d17
    fadd    d19, d16, d17
    fdiv    d18, d18, d19               // s
    fmul    d19, d18, d18               // z = s^2
    ADDR    x9, Llog64_k                // 1/21, 1/19, ..., 1/3
    ldr     d20, [x9], #8
    mov     w11, #9
2:  ldr     d21, [x9], #8
    fmadd   d20, d20, d19, d21
    subs    w11, w11, #1
    b.ne    2b
    fmul    d20, d20, d19               // z*(1/3 + ...)
    fmadd   d20, d20, d18, d18          // s + s*z*(...)
    fadd    d20, d20, d20               // ln m
    ldp     d16, d17, [x9]              // ln2_hi, ln2_lo (follow the table)
    scvtf   d21, x10                    // e
    fmadd   d20, d21, d17, d20          // ln m + e*ln2_lo
    fmadd   d0, d21, d16, d20           // + e*ln2_hi
    ret

// ----------------------------------------------------------------------------
// _fast_sincos_f64: d0 -> d0 = sin, d1 = cos. Leaf, clobbers d16..d24, x9..x10.
// ----------------------------------------------------------------------------
FUNC(fast_sincos_f64)
    ADDR    x9, Lsc64_k
    ldp     d16, d17, [x9]              // 2/pi, pio2_1
    ldr     d18, [x9, #16]              // pio2_1t
    fmul    d19, d0, d16
    frintn  d19, d19                    // k
    fmsub   d20, d19, d17, d0           // r = x - k*pio2_1
    fmsub   d20, d19, d18, d20          // r -= k*pio2_1t
    fcvtzs  x10, d19
    fmul    d21, d20, d20               // z
    add     x9, x9, #24
    // sin: S6..S1
    ldr     d22, [x9], #8
    .rept 5
    ldr     d23, [x9], #8
    fmadd   d22, d22, d21, d23
    .endr
    fmul    d22, d22, d21
    fmadd   d22, d22, d20, d20          // s = r + r*z*(S1 + ...)
    // cos: C7..C1
    ldr     d23, [x9], #8
    .rept 6
    ldr     d24, [x9], #8
    fmadd   d23, d23, d21, d24
    .endr
    fmov    d24, #1.0
    fmadd   d23, d23, d21, d24          // c = 1 + z*(C1 + ...)
    // quadrant k & 3: 0 (s,c) 1 (c,-s) 2 (-s,-c) 3 (-c,s)
    tst     x10, #1
    fcsel   d0, d23, d22, ne
    fcsel   d1, d22, d23, ne
    fneg    d24, d0
    tst     x10, #2
    fcsel   d0, d24, d0, ne
    add     x10, x10, #1
    fneg    d24, d1
    tst     x10, #2
    fcsel   d1, d24, d1, ne
    ret

FUNC(fast_sincosf)
    fcvt    d0, s0
    mov     x17, x30
    bl      _fast_sincos_f64
    mov     x30, x17
    fcvt    s0, d0
    fcvt    s1, d1
    ret

// ----------------------------------------------------------------------------
// _init_rope_freqs(double *out, u64 head_dim, float theta)
// out[i] = exp(-ln(theta) * (2i) / head_dim), i < head_dim/2  (same op order
// as shared/math.asm)
// ----------------------------------------------------------------------------
FUNC(init_rope_freqs)
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     d8, [sp, #-16]!
    mov     x19, x0
    mov     x20, x1
    fcvt    d0, s0
    bl      _log_f64
    ucvtf   d1, x20
    fdiv    d0, d0, d1
    fneg    d8, d0                      // step
    lsr     x20, x20, #1
    mov     x21, #0
1:  cmp     x21, x20
    b.hs    2f
    lsl     x9, x21, #1
    scvtf   d0, x9
    fmul    d0, d0, d8
    bl      _exp_f64
    str     d0, [x19, x21, lsl #3]
    add     x21, x21, #1
    b       1b
2:  ldr     d8, [sp], #16
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ----------------------------------------------------------------------------
// _compute_rope_cs(float *cos_out, float *sin_out, const double *inv_freq,
//                  u64 half_dim, u64 pos)
// _fast_sincos_f64 only touches d16..d24, x9, x10: keep state in x0..x4, d2.
// ----------------------------------------------------------------------------
FUNC(compute_rope_cs)
    mov     x17, x30
    ucvtf   d2, x4
    mov     x5, #0
1:  cmp     x5, x3
    b.hs    2f
    ldr     d0, [x2, x5, lsl #3]
    fmul    d0, d2, d0                  // angle = pos * inv_freq[i]
    bl      _fast_sincos_f64
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x1, x5, lsl #2]
    str     s1, [x0, x5, lsl #2]
    add     x5, x5, #1
    b       1b
2:  mov     x30, x17
    ret

// ----------------------------------------------------------------------------
// _rope_apply(float *vec, const float *cos_b, const float *sin_b, u64 n_heads,
//             u64 head_dim)
//   out1 = fma(-x2, sin, x1*cos), out2 = fma(x1, sin, x2*cos)
// ----------------------------------------------------------------------------
FUNC(rope_apply)
    lsl     x9, x4, #1                  // half_bytes = head_dim/2 * 4
    lsl     x10, x4, #2                 // head_bytes
1:  cbz     x3, 3f
    add     x11, x0, x9                 // x2_ptr
    mov     x12, #0
2:  ldr     q0, [x0, x12]
    ldr     q1, [x11, x12]
    ldr     q2, [x1, x12]
    ldr     q3, [x2, x12]
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s
    fmul    v5.4s, v1.4s, v2.4s
    fmla    v5.4s, v0.4s, v3.4s
    str     q4, [x0, x12]
    str     q5, [x11, x12]
    add     x12, x12, #16
    cmp     x12, x9
    b.lo    2b
    add     x0, x0, x10
    sub     x3, x3, #1
    b       1b
3:  ret

// ----------------------------------------------------------------------------
// _rmsnorm(float *out, const float *x, const float *w, u64 n, float eps)
// inv = 1 / sqrt(sum(x^2)/n + eps); out = (x * inv) * w. In-place safe.
// ----------------------------------------------------------------------------
FUNC(rmsnorm)
    movi    v16.16b, #0
    movi    v17.16b, #0
    movi    v18.16b, #0
    movi    v19.16b, #0
    mov     x9, x1
    mov     x10, x3
1:  cmp     x10, #16
    b.lo    2f
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x9], #64
    fmla    v16.4s, v4.4s, v4.4s
    fmla    v17.4s, v5.4s, v5.4s
    fmla    v18.4s, v6.4s, v6.4s
    fmla    v19.4s, v7.4s, v7.4s
    sub     x10, x10, #16
    b       1b
2:  cbz     x10, 3f
    ld1     {v4.4s}, [x9], #16
    fmla    v16.4s, v4.4s, v4.4s
    sub     x10, x10, #4
    b       2b
3:  fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    ucvtf   s17, x3
    fdiv    s16, s16, s17
    fadd    s16, s16, s0
    fsqrt   s16, s16
    fmov    s17, #1.0
    fdiv    s16, s17, s16               // inv_rms
4:  cbz     x3, 5f
    ld1     {v4.4s}, [x1], #16
    ld1     {v5.4s}, [x2], #16
    fmul    v4.4s, v4.4s, v16.s[0]
    fmul    v4.4s, v4.4s, v5.4s
    st1     {v4.4s}, [x0], #16
    sub     x3, x3, #4
    b       4b
5:  ret

// ----------------------------------------------------------------------------
// _softmax(float *x, u64 n): x = exp(x - max) / sum
// ----------------------------------------------------------------------------
FUNC(softmax)
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    // pass 1: max (scalar, any n >= 1)
    ldr     s1, [x0]
    mov     x9, #1
1:  cmp     x9, x1
    b.hs    2f
    ldr     s2, [x0, x9, lsl #2]
    fmax    s1, s1, s2
    add     x9, x9, #1
    b       1b
2:  dup     v1.4s, v1.s[0]
    // pass 2a: 4-wide exp(x - max) + sum  (v1..v4 survive _fast_expf_x4)
    movi    v3.16b, #0
    mov     x2, #0
3:  add     x3, x2, #4
    cmp     x3, x1
    b.hi    4f
    add     x4, x0, x2, lsl #2
    ldr     q0, [x4]
    fsub    v0.4s, v0.4s, v1.4s
    bl      _fast_expf_x4               // keeps x0..x8
    fadd    v3.4s, v3.4s, v0.4s
    str     q0, [x4]
    mov     x2, x3
    b       3b
4:  faddp   v3.4s, v3.4s, v3.4s
    faddp   s3, v3.2s
    // pass 2b: scalar tail
5:  cmp     x2, x1
    b.hs    6f
    ldr     s0, [x0, x2, lsl #2]
    fsub    s0, s0, s1
    bl      _fast_expf_scalar
    fadd    s3, s3, s0
    str     s0, [x0, x2, lsl #2]
    add     x2, x2, #1
    b       5b
    // pass 3: * 1/sum
6:  fmov    s2, #1.0
    fdiv    s2, s2, s3
    mov     x2, #0
7:  add     x3, x2, #4
    cmp     x3, x1
    b.hi    8f
    add     x4, x0, x2, lsl #2
    ldr     q0, [x4]
    fmul    v0.4s, v0.4s, v2.s[0]
    str     q0, [x4]
    mov     x2, x3
    b       7b
8:  cmp     x2, x1
    b.hs    9f
    ldr     s0, [x0, x2, lsl #2]
    fmul    s0, s0, s2
    str     s0, [x0, x2, lsl #2]
    add     x2, x2, #1
    b       8b
9:  ldp     x29, x30, [sp], #16
    ret

// ----------------------------------------------------------------------------
// _silu_mul(float *gate_inout, const float *up, u64 n): g = g*u / (1 + exp(-g))
// ----------------------------------------------------------------------------
FUNC(silu_mul)
    // overflow-free (as shared/math.asm): e = exp(-|x|),
    // out = (x * (x < 0 ? e : 1) / (1 + e)) * up ; scalar tail for n % 4
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    fmov    v1.4s, #1.0
1:  cmp     x2, #4
    b.lo    2f
    ldr     q2, [x0]
    fabs    v0.4s, v2.4s
    fneg    v0.4s, v0.4s
    bl      _fast_expf_x4               // e
    cmlt    v4.4s, v2.4s, #0
    bsl     v4.16b, v0.16b, v1.16b      // num
    fmul    v4.4s, v2.4s, v4.4s
    fadd    v0.4s, v0.4s, v1.4s
    fdiv    v4.4s, v4.4s, v0.4s
    ld1     {v3.4s}, [x1], #16
    fmul    v4.4s, v4.4s, v3.4s
    st1     {v4.4s}, [x0], #16
    sub     x2, x2, #4
    b       1b
2:  cbz     x2, 3f
    ldr     s2, [x0]
    fabs    s0, s2
    fneg    s0, s0
    bl      _fast_expf_scalar
    fcmp    s2, #0.0
    fcsel   s4, s0, s1, mi
    fmul    s4, s2, s4
    fadd    s0, s0, s1
    fdiv    s4, s4, s0
    ldr     s3, [x1], #4
    fmul    s4, s4, s3
    str     s4, [x0], #4
    sub     x2, x2, #1
    b       2b
3:  ldp     x29, x30, [sp], #16
    ret

// ----------------------------------------------------------------------------
// _vec_add(float *dst_inout, const float *src, u64 n)
// ----------------------------------------------------------------------------
FUNC(vec_add)
1:  cmp     x2, #4
    b.lo    2f
    ldr     q0, [x0]
    ld1     {v1.4s}, [x1], #16
    fadd    v0.4s, v0.4s, v1.4s
    st1     {v0.4s}, [x0], #16
    sub     x2, x2, #4
    b       1b
2:  cbz     x2, 3f
    ldr     s0, [x0]
    ldr     s1, [x1], #4
    fadd    s0, s0, s1
    str     s0, [x0], #4
    sub     x2, x2, #1
    b       2b
3:  ret

// ----------------------------------------------------------------------------
// _argmax_f32(const float *x, u64 n) -> x0 (first index of the maximum)
// ----------------------------------------------------------------------------
FUNC(argmax_f32)
    ldr     s0, [x0]
    mov     x9, #0                      // best index
    mov     x10, #1
1:  cmp     x10, x1
    b.hs    2f
    ldr     s1, [x0, x10, lsl #2]
    fcmp    s1, s0
    fcsel   s0, s1, s0, gt
    csel    x9, x10, x9, gt
    add     x10, x10, #1
    b       1b
2:  mov     x0, x9
    ret

// ----------------------------------------------------------------------------
// _sample_top_p(logits x0, probs x1, vocab x2, temp s0, topp s1, &rng x3) -> x0
// Port of shared/math.asm sample_top_p (same arithmetic, same RNG stream):
//   probs = softmax(logits * (1/temp)); u = (xorshift64* >> 40) * 2^-24
//   1 - topp <= 1e-5 : walk the full CDF until cum >= u (else vocab - 1)
//   otherwise        : keep p >= max_p * (1 - topp), walk the kept CDF until
//                      cum >= u * kept_sum (else the last kept index)
// ----------------------------------------------------------------------------
FUNC(sample_top_p)
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     d8, [sp, #-16]!
    mov     x19, x0                     // logits
    mov     x20, x1                     // probs
    mov     x21, x2                     // vocab
    mov     x22, x3                     // &rng_state
    fmov    s8, s1                      // topp
    fmov    s2, #1.0
    fdiv    s2, s2, s0                  // inv_temp
    mov     x9, #0
1:  add     x10, x9, #4
    cmp     x10, x21
    b.hi    2f
    add     x11, x19, x9, lsl #2
    ldr     q3, [x11]
    fmul    v3.4s, v3.4s, v2.s[0]
    add     x11, x20, x9, lsl #2
    str     q3, [x11]
    mov     x9, x10
    b       1b
2:  cmp     x9, x21
    b.hs    3f
    ldr     s3, [x19, x9, lsl #2]
    fmul    s3, s3, s2
    str     s3, [x20, x9, lsl #2]
    add     x9, x9, #1
    b       2b
3:  mov     x0, x20
    mov     x1, x21
    bl      _softmax
    // xorshift64* -> u in [0, 1)
    ldr     x9, [x22]
    eor     x9, x9, x9, lsr #12
    eor     x9, x9, x9, lsl #25
    eor     x9, x9, x9, lsr #27
    str     x9, [x22]
    movz    x10, #0xDD1D
    movk    x10, #0x4F6C, lsl #16
    movk    x10, #0xF491, lsl #32
    movk    x10, #0x2545, lsl #48
    mul     x9, x9, x10
    lsr     x9, x9, #40                 // top 24 bits
    scvtf   s0, w9
    ADDR    x10, Lsample_k
    ldp     s1, s4, [x10]               // 2^-24, 1e-5
    fmul    s0, s0, s1                  // u
    fmov    s5, #1.0
    fsub    s5, s5, s8                  // 1 - topp
    fcmp    s5, s4
    b.ls    Lstp_full
    // max prob (scalar, in order)
    ldr     s3, [x20]
    mov     x9, #1
4:  cmp     x9, x21
    b.hs    5f
    ldr     s7, [x20, x9, lsl #2]
    fmax    s3, s3, s7
    add     x9, x9, #1
    b       4b
5:  ldr     s1, [x10, #8]               // f_min_p = 1.0 (kept for parity)
    fmul    s3, s3, s1
    fmul    s3, s3, s5                  // threshold = max_p * (1 - topp)
    movi    d6, #0
    mov     x9, #0
6:  cmp     x9, x21
    b.hs    7f
    ldr     s7, [x20, x9, lsl #2]
    fcmp    s7, s3
    b.mi    61f
    fadd    s6, s6, s7
61: add     x9, x9, #1
    b       6b
7:  fmul    s0, s0, s6                  // target = u * kept_sum
    movi    d6, #0
    mov     x9, #0
    mov     x2, #0                      // last kept index
8:  cmp     x9, x21
    b.hs    9f
    ldr     s7, [x20, x9, lsl #2]
    fcmp    s7, s3
    b.mi    81f
    mov     x2, x9
    fadd    s6, s6, s7
    fcmp    s6, s0
    b.ge    Lstp_ret
81: add     x9, x9, #1
    b       8b
9:  mov     x9, x2
    b       Lstp_ret
Lstp_full:
    movi    d6, #0
    mov     x9, #0
10: cmp     x9, x21
    b.hs    11f
    ldr     s7, [x20, x9, lsl #2]
    fadd    s6, s6, s7
    fcmp    s6, s0
    b.ge    Lstp_ret
    add     x9, x9, #1
    b       10b
11: sub     x9, x21, #1
Lstp_ret:
    mov     x0, x9
    ldr     d8, [sp], #16
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// ============================================================================
    .section __TEXT,__const
    .p2align 4
Lsample_k:
    .float  5.960464477539063e-8, 1.0e-5, 1.0, 0.0   // 2^-24, f_tiny, f_min_p
Lexpf_k:
    .float  -87.33654, 88.0, 1.44269504088896341, 0.693359375
    .float  -2.12194440e-4, 0.5, 0.16666666666666666, 0.041666666666666664
    .float  0.008333333333333333, 0.001388888888888889, 0.0001984126984126984, 1.0

    .p2align 3
Lexp64_k:
    .double 1.44269504088896338700e+00   // log2e
    .double 6.93147180369123816490e-01   // ln2_hi
    .double 1.90821492927058770002e-10   // ln2_lo
    .double 1.6059043836821613e-10       // 1/13!
    .double 2.08767569878681e-09         // 1/12!
    .double 2.505210838544172e-08        // 1/11!
    .double 2.755731922398589e-07        // 1/10!
    .double 2.7557319223985893e-06       // 1/9!
    .double 2.48015873015873e-05         // 1/8!
    .double 0.0001984126984126984        // 1/7!
    .double 0.001388888888888889         // 1/6!
    .double 0.008333333333333333         // 1/5!
    .double 0.041666666666666664         // 1/4!
    .double 0.16666666666666666          // 1/3!
    .double 0.5                          // 1/2!
    .double 1.0                          // 1/1!

Llog64_sqrt2:
    .quad   0x3FF6A09E667F3BCD
Llog64_k:
    .double 0.047619047619047616         // 1/21
    .double 0.05263157894736842          // 1/19
    .double 0.058823529411764705         // 1/17
    .double 0.06666666666666667          // 1/15
    .double 0.07692307692307693          // 1/13
    .double 0.09090909090909091          // 1/11
    .double 0.1111111111111111           // 1/9
    .double 0.14285714285714285          // 1/7
    .double 0.2                          // 1/5
    .double 0.3333333333333333           // 1/3
    .double 6.93147180369123816490e-01   // ln2_hi
    .double 1.90821492927058770002e-10   // ln2_lo

Lsc64_k:
    .double 6.36619772367581382433e-01   // 2/pi
    .double 1.57079632673412561417e+00   // pio2_1
    .double 6.07710050650619224932e-11   // pio2_1t
    // sin S6..S1
    .double 1.6059043836821613e-10       // 1/13!
    .double -2.505210838544172e-08       // -1/11!
    .double 2.7557319223985893e-06       // 1/9!
    .double -0.0001984126984126984       // -1/7!
    .double 0.008333333333333333         // 1/5!
    .double -0.16666666666666666         // -1/3!
    // cos C7..C1
    .double -1.1470745597729725e-11      // -1/14!
    .double 2.08767569878681e-09         // 1/12!
    .double -2.755731922398589e-07       // -1/10!
    .double 2.48015873015873e-05         // 1/8!
    .double -0.001388888888888889        // -1/6!
    .double 0.041666666666666664         // 1/4!
    .double -0.5                         // -1/2!
