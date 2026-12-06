// ============================================================================
// matmul.S — AArch64 NEON Q8_0 x Q8_0 matmul (port of shared/matmul.asm, FAST_Q8=1)
//
// Weight layout: identical to shared/matmul.asm (per-row split Q8_0, block 32):
//   v2 (fp16 scales): row_stride = K + K/16; [K int8][K/32 fp16]
//   v1 (fp32 scales): row_stride = K + K/8;  [K int8][K/32 fp32]
//
// Kernel: per 32-byte block two SDOT (int8 x int8 -> int32, exact), four blocks
// reduced with ADDP into one int32x4, SCVTF, then ONE FMLA with (sw * sx) x4.
// out[r] = sum_b float(dot_b) * (sw_b * sx_b), same math as the AVX2 kernel.
// M1 has FEAT_DotProd but no I8MM: SDOT only, no SMMLA.
//
// Functions:
//   _matmul_set_fp16     : (u64 is_fp16)
//   _quantize_x_q8_0     : (const float *x, u64 K)           -> q8_xq / q8_xs / q8_xsum
//   _quantize_x_q8_0_to  : (const float *x, u64 K, int8 *dst_q, float *dst_s)
//   _dequant_row_q8_0    : (const void *row, float *out, u64 K)
//   _matmul_q8_0_range   : (const void *W, const float *x, float *out, u64 K,
//                           u64 r0, u64 r1)   x is unused (reads q8_xq/q8_xs)
//   _matmul_q8_0_batch_range : (const void *W, float *out, u64 K, u64 r0, u64 r1)
//                           batched prefill (q8b_n tokens), see below
//   _dot_f32             : (const float *a, const float *b, u64 n) -> s0
//   _saxpy_f32           : (float *dst, const float *src, u64 n, float alpha)
// ============================================================================

#include "macros.h"

#define Q8_MAX_K 16384
#ifndef CPU_PB
#define CPU_PB   32     // CPU batched-prefill chunk (tokens), as x86 PREFILL_BATCH
#endif

    .text

FUNC(matmul_set_fp16)
    cmp     x0, #0
    cset    w9, ne
    ADDR    x10, _g_fp16_scales
    str     w9, [x10]
    ret

// _matmul_set_wq4(u64 wtype): 0 = Q8_0, 1 = Q4_0, 2 = Q4_K for every
// following _matmul_q8_0_range call (set before waking workers)
FUNC(matmul_set_wq4)
    ADDR    x10, _g_wq4
    str     w0, [x10]
    ret

// ----------------------------------------------------------------------------
// _quantize_x_q8_0(const float *x, u64 K)
// _quantize_x_q8_0_to(const float *x, u64 K, int8 *dst_q, float *dst_s)
//   sx = amax * (1/127), q = clamp(rint(x * (127/amax)), -127, 127)
//   q8_xsum[b] = sx * sum(q[b])  (Q4_K min term; always the global buffer)
// ----------------------------------------------------------------------------
FUNC(quantize_x_q8_0)
    ADDR    x2, _q8_xf
    str     x0, [x2]                    // FP32 x for _matmul_q8_f32_range (exact mode)
    ADDR    x2, _q8_xq
    ADDR    x3, _q8_xs
FUNC(quantize_x_q8_0_to)
    ADDR    x4, _q8_xsum
    lsr     x5, x1, #5                  // nb
    ADDR    x9, Lq8_k
    ldp     s24, s25, [x9]              // 1/127, 127
    movi    v26.16b, #0x81              // -127 x16
    movi    v27.16b, #0
1:  cbz     x5, 2f
    ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
    fabs    v16.4s, v0.4s
    fabs    v17.4s, v1.4s
    fabs    v18.4s, v2.4s
    fabs    v19.4s, v3.4s
    fabs    v20.4s, v4.4s
    fabs    v21.4s, v5.4s
    fabs    v22.4s, v6.4s
    fabs    v23.4s, v7.4s
    fmax    v16.4s, v16.4s, v17.4s
    fmax    v18.4s, v18.4s, v19.4s
    fmax    v20.4s, v20.4s, v21.4s
    fmax    v22.4s, v22.4s, v23.4s
    fmax    v16.4s, v16.4s, v18.4s
    fmax    v20.4s, v20.4s, v22.4s
    fmax    v16.4s, v16.4s, v20.4s
    fmaxv   s16, v16.4s                 // amax
    fmul    s28, s16, s24               // sx (v28: not reused below)
    str     s28, [x3], #4
    fdiv    s18, s25, s16               // 127 / amax  (inf when amax == 0)
    fcmp    s16, #0.0
    fcsel   s18, s18, s27, gt           // inv = 0 if amax == 0
    fmul    v0.4s, v0.4s, v18.s[0]
    fmul    v1.4s, v1.4s, v18.s[0]
    fmul    v2.4s, v2.4s, v18.s[0]
    fmul    v3.4s, v3.4s, v18.s[0]
    fmul    v4.4s, v4.4s, v18.s[0]
    fmul    v5.4s, v5.4s, v18.s[0]
    fmul    v6.4s, v6.4s, v18.s[0]
    fmul    v7.4s, v7.4s, v18.s[0]
    fcvtns  v0.4s, v0.4s                // round to nearest even (== vcvtps2dq)
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    fcvtns  v6.4s, v6.4s
    fcvtns  v7.4s, v7.4s
    sqxtn   v16.4h, v0.4s
    sqxtn2  v16.8h, v1.4s
    sqxtn   v17.4h, v2.4s
    sqxtn2  v17.8h, v3.4s
    sqxtn   v18.4h, v4.4s
    sqxtn2  v18.8h, v5.4s
    sqxtn   v19.4h, v6.4s
    sqxtn2  v19.8h, v7.4s
    sqxtn   v20.8b, v16.8h
    sqxtn2  v20.16b, v17.8h
    sqxtn   v21.8b, v18.8h
    sqxtn2  v21.16b, v19.8h
    smax    v20.16b, v20.16b, v26.16b   // clamp >= -127
    smax    v21.16b, v21.16b, v26.16b
    st1     {v20.16b, v21.16b}, [x2], #32
    saddlp  v22.8h, v20.16b
    sadalp  v22.8h, v21.16b
    saddlv  s22, v22.8h
    scvtf   s22, s22
    fmul    s22, s22, s28
    str     s22, [x4], #4
    sub     x5, x5, #1
    b       1b
2:  ret

// ----------------------------------------------------------------------------
// _dequant_row_q8_0(const void *row, float *out, u64 K)
// ----------------------------------------------------------------------------
FUNC(dequant_row_q8_0)
    add     x9, x0, x2                  // scales
    ADDR    x10, _g_fp16_scales
    ldr     w10, [x10]
    lsr     x11, x2, #5
1:  cbz     x11, 3f
    cbz     w10, 2f
    ldr     h16, [x9], #2
    fcvt    s16, h16
    b       4f
2:  ldr     s16, [x9], #4
4:  ld1     {v0.16b, v1.16b}, [x0], #32
    sxtl    v2.8h, v0.8b
    sxtl2   v3.8h, v0.16b
    sxtl    v4.8h, v1.8b
    sxtl2   v5.8h, v1.16b
    sxtl    v20.4s, v2.4h
    sxtl2   v21.4s, v2.8h
    sxtl    v22.4s, v3.4h
    sxtl2   v23.4s, v3.8h
    sxtl    v24.4s, v4.4h
    sxtl2   v25.4s, v4.8h
    sxtl    v26.4s, v5.4h
    sxtl2   v27.4s, v5.8h
    scvtf   v20.4s, v20.4s
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmul    v20.4s, v20.4s, v16.s[0]
    fmul    v21.4s, v21.4s, v16.s[0]
    fmul    v22.4s, v22.4s, v16.s[0]
    fmul    v23.4s, v23.4s, v16.s[0]
    fmul    v24.4s, v24.4s, v16.s[0]
    fmul    v25.4s, v25.4s, v16.s[0]
    fmul    v26.4s, v26.4s, v16.s[0]
    fmul    v27.4s, v27.4s, v16.s[0]
    st1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x1], #64
    st1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x1], #64
    sub     x11, x11, #1
    b       1b
3:  ret

// ----------------------------------------------------------------------------
// ROWDOT fp16: one row . q8_xq -> s0
// In: x9 = row weights, x10 = row scales, x11 = xq, x12 = xs, x14 = K & ~127,
//     x15 = K. Clobbers x13, x16, x17, v0..v7, v16..v29.
// ----------------------------------------------------------------------------
.macro ROWDOT is_fp16
    movi    v0.16b, #0                  // f32 accumulator (4 blocks per lane)
    movi    v1.16b, #0                  // scalar tail accumulator (lane 0)
    mov     x13, #0
    cbz     x14, 2f
1:  ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x9], #64
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [x11], #64
    movi    v4.16b, #0
    movi    v5.16b, #0
    movi    v6.16b, #0
    movi    v7.16b, #0
    sdot    v4.4s, v16.16b, v24.16b
    sdot    v5.4s, v18.16b, v26.16b
    ld1     {v20.16b, v21.16b, v22.16b, v23.16b}, [x9], #64
    sdot    v4.4s, v17.16b, v25.16b
    sdot    v5.4s, v19.16b, v27.16b
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [x11], #64
    sdot    v6.4s, v20.16b, v24.16b
    sdot    v7.4s, v22.16b, v26.16b
    sdot    v6.4s, v21.16b, v25.16b
    sdot    v7.4s, v23.16b, v27.16b
    addp    v4.4s, v4.4s, v5.4s
    addp    v6.4s, v6.4s, v7.4s
    addp    v4.4s, v4.4s, v6.4s         // [dot_b0, dot_b1, dot_b2, dot_b3]
    scvtf   v4.4s, v4.4s
.if \is_fp16
    ldr     d28, [x10], #8
    fcvtl   v28.4s, v28.4h
.else
    ldr     q28, [x10], #16
.endif
    ldr     q29, [x12], #16
    fmul    v28.4s, v28.4s, v29.4s      // sw * sx
    fmla    v0.4s, v4.4s, v28.4s
    add     x13, x13, #128
    cmp     x13, x14
    b.lo    1b
2:  cmp     x13, x15
    b.hs    3f
    ld1     {v16.16b, v17.16b}, [x9], #32
    ld1     {v24.16b, v25.16b}, [x11], #32
    movi    v4.16b, #0
    sdot    v4.4s, v16.16b, v24.16b
    sdot    v4.4s, v17.16b, v25.16b
    addv    s4, v4.4s
    scvtf   s4, s4
.if \is_fp16
    ldr     h28, [x10], #2
    fcvt    s28, h28
.else
    ldr     s28, [x10], #4
.endif
    ldr     s29, [x12], #4
    fmul    s28, s28, s29
    fmadd   s1, s4, s28, s1
    add     x13, x13, #32
    b       2b
3:  faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fadd    s0, s0, s1
.endm

// ----------------------------------------------------------------------------
// _matmul_q8_0_range(const void *W, const float *x, float *out, u64 K, u64 r0, u64 r1)
// Every row runs the same op sequence: bit-identical for any r0/r1 split.
// ----------------------------------------------------------------------------
FUNC(matmul_q8_0_range)
    ADDR    x9, _g_wq4
    ldr     w9, [x9]
    cbz     w9, 10f
    b       _matmul_q4_dispatch         // Mach-O: no conditional branch to a global
10:
    subs    x6, x5, x4                  // rows
    b.le    19f
    add     x2, x2, x4, lsl #2          // out + r0
    mov     x15, x3                     // K
    and     x14, x3, #~127              // K & ~127
    ADDR    x9, _g_fp16_scales
    ldr     w9, [x9]
    cbnz    w9, 15f
    // ---- v1: fp32 scales ----
    add     x8, x3, x3, lsr #3          // stride
    madd    x7, x4, x8, x0              // row = W + r0 * stride
11: mov     x9, x7
    add     x10, x7, x15
    ADDR    x11, _q8_xq
    ADDR    x12, _q8_xs
    ROWDOT  0
    str     s0, [x2], #4
    add     x7, x7, x8
    subs    x6, x6, #1
    b.ne    11b
    b       19f
    // ---- v2: fp16 scales ----
15: add     x8, x3, x3, lsr #4
    madd    x7, x4, x8, x0
16: mov     x9, x7
    add     x10, x7, x15
    ADDR    x11, _q8_xq
    ADDR    x12, _q8_xs
    ROWDOT  1
    str     s0, [x2], #4
    add     x7, x7, x8
    subs    x6, x6, #1
    b.ne    16b
19: ret

// ----------------------------------------------------------------------------
// _matmul_q8_f32_range(W, x, out, K, r0, r1): Q8_0 weights x FP32 activations
// (x86 FAST_Q8=0, = scripts/verify_ref.py matvec_q8_f32). Per block b:
//   t_b = sum_j f32(w_j) * x_j  (4 lanes) ;  acc += t_b * s_b ; out = sum lanes
// No activation rounding: used by --exact to check the engine against the
// FP32-activation reference without Q8 quantization noise.
// ----------------------------------------------------------------------------
.macro F32BLK is_fp16
    ld1     {v16.16b, v17.16b}, [x9], #32
    ld1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x11], #64
    ld1     {v28.4s, v29.4s, v30.4s, v31.4s}, [x11], #64
    sxtl    v18.8h, v16.8b
    sxtl2   v19.8h, v16.16b
    sxtl    v20.8h, v17.8b
    sxtl2   v21.8h, v17.16b
    sxtl    v4.4s, v18.4h
    sxtl2   v5.4s, v18.8h
    sxtl    v6.4s, v19.4h
    sxtl2   v7.4s, v19.8h
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmul    v2.4s, v4.4s, v24.4s
    fmul    v3.4s, v5.4s, v25.4s
    fmla    v2.4s, v6.4s, v26.4s
    fmla    v3.4s, v7.4s, v27.4s
    sxtl    v4.4s, v20.4h
    sxtl2   v5.4s, v20.8h
    sxtl    v6.4s, v21.4h
    sxtl2   v7.4s, v21.8h
    scvtf   v4.4s, v4.4s
    scvtf   v5.4s, v5.4s
    scvtf   v6.4s, v6.4s
    scvtf   v7.4s, v7.4s
    fmla    v2.4s, v4.4s, v28.4s
    fmla    v3.4s, v5.4s, v29.4s
    fmla    v2.4s, v6.4s, v30.4s
    fmla    v3.4s, v7.4s, v31.4s
    fadd    v2.4s, v2.4s, v3.4s
.if \is_fp16
    ldr     h1, [x10], #2
    fcvt    s1, h1
.else
    ldr     s1, [x10], #4
.endif
    fmla    v0.4s, v2.4s, v1.s[0]
.endm

FUNC(matmul_q8_f32_range)
    subs    x6, x5, x4
    b.le    19f
    add     x2, x2, x4, lsl #2
    lsr     x13, x3, #5                 // blocks
    ADDR    x9, _g_fp16_scales
    ldr     w15, [x9]
    cbz     w15, 1f
    add     x8, x3, x3, lsr #4
    b       2f
1:  add     x8, x3, x3, lsr #3
2:  madd    x7, x4, x8, x0
11: mov     x9, x7
    add     x10, x7, x3
    mov     x11, x1
    mov     x12, x13
    movi    v0.16b, #0
    cbz     w15, 13f
12: F32BLK  1
    subs    x12, x12, #1
    b.ne    12b
    b       14f
13: F32BLK  0
    subs    x12, x12, #1
    b.ne    13b
14: faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x2], #4
    add     x7, x7, x8
    subs    x6, x6, #1
    b.ne    11b
19: ret

// _matmul_q4_dispatch (Q4_0 / Q4_K) lives in matmul_q4.S

// ----------------------------------------------------------------------------
// _matmul_q8_0_batch_range(const void *W, float *out, u64 K, u64 r0, u64 r1)
// Batched prefill (role of shared/matmul.asm matmul_q8_0_batch_range): for each
// weight row r in [r0, r1), for each token b in [0, _q8b_n):
//   out[b * _q8b_ostride + r * 4] = dot(W[r], token b's Q8_0 activations)
// with token b quantized at _q8b_xq + b*Q8_MAX_K / _q8b_xs + b*Q8B_XS_STRIDE.
// Row-outer / token-inner: a weight row is read from DRAM once and reused from
// L1 for the other tokens. Each (row, token) runs the same ROWDOT as
// _matmul_q8_0_range, so results are bit-identical to the per-token path.
// Q8_0 weights only (the caller keeps Q4 and --exact on the per-token path).
// ----------------------------------------------------------------------------
#define Q8B_XS_STRIDE (Q8_MAX_K / 32 * 4)
.macro BROWS is_fp16
Lbr_row\@:
    mov     x3, #0                      // token b
    mov     x5, x1                      // &out[0][r]
    ADDR    x16, _q8b_xq
    ADDR    x17, _q8b_xs
Lbr_tok\@:
    mov     x9, x7
    add     x10, x7, x15
    mov     x11, x16
    mov     x12, x17
    ROWDOT  \is_fp16
    str     s0, [x5]
    add     x5, x5, x2
    add     x16, x16, #Q8_MAX_K
    add     x17, x17, #Q8B_XS_STRIDE
    add     x3, x3, #1
    cmp     x3, x0
    b.lo    Lbr_tok\@
    add     x7, x7, x8
    add     x1, x1, #4
    subs    x6, x6, #1
    b.ne    Lbr_row\@
.endm

FUNC(matmul_q8_0_batch_range)
    subs    x6, x4, x3                  // rows
    b.le    19f
    add     x1, x1, x3, lsl #2          // &out[0][r0]
    mov     x15, x2                     // K
    and     x14, x2, #~127              // K & ~127
    ADDR    x9, _g_fp16_scales
    ldr     w9, [x9]
    cbnz    w9, 15f
    add     x8, x2, x2, lsr #3          // v1 stride
    madd    x7, x3, x8, x0
    ADDR    x9, _q8b_n
    ldr     x0, [x9]                    // tokens
    ADDR    x9, _q8b_ostride
    ldr     x2, [x9]                    // output token stride (bytes)
    BROWS   0
    b       19f
15: add     x8, x2, x2, lsr #4          // v2 stride
    madd    x7, x3, x8, x0
    ADDR    x9, _q8b_n
    ldr     x0, [x9]
    ADDR    x9, _q8b_ostride
    ldr     x2, [x9]
    BROWS   1
19: ret

// ----------------------------------------------------------------------------
// _dot_f32(a, b, n) -> s0 ; _saxpy_f32(dst, src, n, alpha): dst += alpha*src
// ----------------------------------------------------------------------------
FUNC(dot_f32)
    movi    v0.16b, #0
    movi    v1.16b, #0
1:  cmp     x2, #8
    b.lo    2f
    ld1     {v2.4s, v3.4s}, [x0], #32
    ld1     {v4.4s, v5.4s}, [x1], #32
    fmla    v0.4s, v2.4s, v4.4s
    fmla    v1.4s, v3.4s, v5.4s
    sub     x2, x2, #8
    b       1b
2:  cmp     x2, #4
    b.lo    3f
    ld1     {v2.4s}, [x0], #16
    ld1     {v4.4s}, [x1], #16
    fmla    v0.4s, v2.4s, v4.4s
    sub     x2, x2, #4
3:  fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
4:  cbz     x2, 5f                      // scalar tail for n % 4
    ldr     s2, [x0], #4
    ldr     s4, [x1], #4
    fmadd   s0, s2, s4, s0
    sub     x2, x2, #1
    b       4b
5:  ret

FUNC(saxpy_f32)
1:  cmp     x2, #4
    b.lo    2f
    ldr     q1, [x0]
    ld1     {v2.4s}, [x1], #16
    fmla    v1.4s, v2.4s, v0.s[0]
    st1     {v1.4s}, [x0], #16
    sub     x2, x2, #4
    b       1b
2:  cbz     x2, 3f
    ldr     s1, [x0]
    ldr     s2, [x1], #4
    fmadd   s1, s2, s0, s1
    str     s1, [x0], #4
    sub     x2, x2, #1
    b       2b
3:  ret

// ============================================================================
    .section __TEXT,__const
    .p2align 2
Lq8_k:
    .float  0.007874015748031496, 127.0

    .zerofill __DATA,__bss,_q8_xq,Q8_MAX_K,6
    .zerofill __DATA,__bss,_q8_xs,(Q8_MAX_K/32*4),6
    .zerofill __DATA,__bss,_q8_xsum,(Q8_MAX_K/32*4),6
    .zerofill __DATA,__bss,_g_fp16_scales,4,2
    .zerofill __DATA,__bss,_g_wq4,4,2
    .zerofill __DATA,__bss,_q8_xf,8,3
    .zerofill __DATA,__bss,_g_exact,4,2
    // batched prefill activations (CPU_PB tokens), see _matmul_q8_0_batch_range
    .zerofill __DATA,__bss,_q8b_xq,(CPU_PB*Q8_MAX_K),6
    .zerofill __DATA,__bss,_q8b_xs,(CPU_PB*Q8B_XS_STRIDE),6
    .zerofill __DATA,__bss,_q8b_n,8,3
    .zerofill __DATA,__bss,_q8b_ostride,8,3
    .globl _q8b_xq
    .globl _q8b_xs
    .globl _q8b_n
    .globl _q8b_ostride
    .globl _q8_xf
    .globl _g_exact
    .globl _q8_xq
    .globl _q8_xs
    .globl _q8_xsum
    .globl _g_fp16_scales
    .globl _g_wq4
