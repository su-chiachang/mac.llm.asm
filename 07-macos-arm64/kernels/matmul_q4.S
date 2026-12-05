// ============================================================================
// matmul_q4.S — AArch64 NEON Q4_0 / Q4_K x Q8_0 kernels (port of the FAST_Q8
// Q4 paths in shared/matmul.asm). Row layout identical to the x86 engine:
//   row_stride = K/2 + K/16
//   [K/2 packed nibbles][Q4_0: K/32 fp16 scales | Q4_K: K/256 x 16 B headers]
// Packed group g (32 bytes) = weights 64g..64g+63: byte j low nibble -> weight
// 64g+j (block 2g), high nibble -> 64g+32+j (block 2g+1).
//
// Functions:
//   _dequant_row_q4_0   : (const void *row, float *out, u64 K)
//   _matmul_q4_0_range  : (W, x, out, K, r0, r1)   K % 64 == 0
//   _matmul_q4k_range   : (W, x, out, K, r0, r1)   K % 256 == 0
//   _matmul_q4_dispatch : tail-called by _matmul_q8_0_range when g_wq4 != 0
// ============================================================================

#include "macros.h"

    .text

FUNC(matmul_q4_dispatch)
    ADDR    x9, _g_wq4
    ldr     w9, [x9]
    cmp     w9, #2
    b.ne    1f
    b       _matmul_q4k_range
1:  b       _matmul_q4_0_range

// unpack one 32-byte packed group in \src into signed codes:
//   \lo = low nibbles - \bias, \hi = high nibbles - \bias  (bias reg may be zero)
.macro UNPACK4 src, lo, hi, mask, bias
    and     \lo\().16b, \src\().16b, \mask\().16b
    ushr    \hi\().16b, \src\().16b, #4
    sub     \lo\().16b, \lo\().16b, \bias\().16b
    sub     \hi\().16b, \hi\().16b, \bias\().16b
.endm

// ----------------------------------------------------------------------------
// _dequant_row_q4_0(const void *row, float *out, u64 K): w = (c - 8) * d
// ----------------------------------------------------------------------------
FUNC(dequant_row_q4_0)
    add     x9, x0, x2, lsr #1          // scales
    lsr     x10, x2, #5                 // blocks
    movi    v30.16b, #0x0F
    movi    v31.16b, #8
    mov     x11, #0                     // block index
1:  cmp     x11, x10
    b.hs    3f
    tst     x11, #1
    b.ne    2f
    ld1     {v0.16b, v1.16b}, [x0], #32 // new group: blocks 2g, 2g+1
    UNPACK4 v0, v2, v4, v30, v31
    UNPACK4 v1, v3, v5, v30, v31
    mov     v6.16b, v2.16b              // current block = low nibbles
    mov     v7.16b, v3.16b
    b       4f
2:  mov     v6.16b, v4.16b              // odd block = high nibbles
    mov     v7.16b, v5.16b
4:  ldr     h16, [x9], #2
    fcvt    s16, h16
    sxtl    v18.8h, v6.8b
    sxtl2   v19.8h, v6.16b
    sxtl    v20.8h, v7.8b
    sxtl2   v21.8h, v7.16b
    sxtl    v22.4s, v18.4h
    sxtl2   v23.4s, v18.8h
    sxtl    v24.4s, v19.4h
    sxtl2   v25.4s, v19.8h
    sxtl    v26.4s, v20.4h
    sxtl2   v27.4s, v20.8h
    sxtl    v28.4s, v21.4h
    sxtl2   v29.4s, v21.8h
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    scvtf   v28.4s, v28.4s
    scvtf   v29.4s, v29.4s
    fmul    v22.4s, v22.4s, v16.s[0]
    fmul    v23.4s, v23.4s, v16.s[0]
    fmul    v24.4s, v24.4s, v16.s[0]
    fmul    v25.4s, v25.4s, v16.s[0]
    fmul    v26.4s, v26.4s, v16.s[0]
    fmul    v27.4s, v27.4s, v16.s[0]
    fmul    v28.4s, v28.4s, v16.s[0]
    fmul    v29.4s, v29.4s, v16.s[0]
    st1     {v22.4s, v23.4s, v24.4s, v25.4s}, [x1], #64
    st1     {v26.4s, v27.4s, v28.4s, v29.4s}, [x1], #64
    add     x11, x11, #1
    b       1b
3:  ret

// ----------------------------------------------------------------------------
// _matmul_q4_0_range(W, x, out, K, r0, r1)
// Per 128 weights: 64 packed bytes -> 4 blocks, 8 SDOT, ADDP -> int32x4,
// SCVTF, one FMLA with (d_w * xs) x4. K % 128 == 64 tail: one group, 2 lanes.
// ----------------------------------------------------------------------------
FUNC(matmul_q4_0_range)
    subs    x6, x5, x4
    b.le    19f
    add     x2, x2, x4, lsl #2
    lsr     x15, x3, #1                 // K/2: scale offset in a row
    add     x8, x15, x3, lsr #4         // stride
    madd    x7, x4, x8, x0
    and     x14, x3, #~127
    movi    v30.16b, #0x0F
    movi    v31.16b, #8
11: mov     x9, x7                      // packed
    add     x10, x7, x15                // fp16 scales
    ADDR    x11, _q8_xq
    ADDR    x12, _q8_xs
    movi    v0.16b, #0
    mov     x13, #0
    cbz     x14, 2f
1:  ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x9], #64
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [x11], #64
    UNPACK4 v16, v20, v22, v30, v31     // group 0: block 0 = v20:?, see below
    UNPACK4 v17, v21, v23, v30, v31
    movi    v4.16b, #0
    movi    v5.16b, #0
    movi    v6.16b, #0
    movi    v7.16b, #0
    sdot    v4.4s, v20.16b, v24.16b     // block 0: low nibbles of group 0
    sdot    v4.4s, v21.16b, v25.16b
    sdot    v5.4s, v22.16b, v26.16b     // block 1: high nibbles of group 0
    sdot    v5.4s, v23.16b, v27.16b
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [x11], #64
    UNPACK4 v18, v20, v22, v30, v31
    UNPACK4 v19, v21, v23, v30, v31
    sdot    v6.4s, v20.16b, v24.16b     // block 2
    sdot    v6.4s, v21.16b, v25.16b
    sdot    v7.4s, v22.16b, v26.16b     // block 3
    sdot    v7.4s, v23.16b, v27.16b
    addp    v4.4s, v4.4s, v5.4s
    addp    v6.4s, v6.4s, v7.4s
    addp    v4.4s, v4.4s, v6.4s
    scvtf   v4.4s, v4.4s
    ldr     d28, [x10], #8
    fcvtl   v28.4s, v28.4h
    ldr     q29, [x12], #16
    fmul    v28.4s, v28.4s, v29.4s
    fmla    v0.4s, v4.4s, v28.4s
    add     x13, x13, #128
    cmp     x13, x14
    b.lo    1b
2:  cmp     x13, x3
    b.hs    3f
    ld1     {v16.16b, v17.16b}, [x9], #32
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [x11], #64
    UNPACK4 v16, v20, v22, v30, v31
    UNPACK4 v17, v21, v23, v30, v31
    movi    v4.16b, #0
    movi    v5.16b, #0
    sdot    v4.4s, v20.16b, v24.16b
    sdot    v4.4s, v21.16b, v25.16b
    sdot    v5.4s, v22.16b, v26.16b
    sdot    v5.4s, v23.16b, v27.16b
    addp    v4.4s, v4.4s, v5.4s
    addp    v4.4s, v4.4s, v4.4s         // [b0, b1, b0, b1]
    scvtf   v4.4s, v4.4s
    ldr     s28, [x10], #4              // 2 fp16, lanes 2..3 = 0
    fcvtl   v28.4s, v28.4h
    ldr     d29, [x12], #8              // 2 xs, lanes 2..3 = 0
    fmul    v28.4s, v28.4s, v29.4s
    fmla    v0.4s, v4.4s, v28.4s
    add     x13, x13, #64
    b       2b
3:  faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x2], #4
    add     x7, x7, x8
    subs    x6, x6, #1
    b.ne    11b
19: ret

// ----------------------------------------------------------------------------
// _matmul_q4k_range(W, x, out, K, r0, r1), K % 256 == 0
// Super-block (256 w): header [fp16 d][fp16 dmin][8 B b_j][u32 hb]
//   sc_j = (b_j & 15) | ((hb >> 2j) & 3) << 4
//   m_j  = (b_j >> 4) | ((hb >> (16 + 2j)) & 3) << 4
//   out = sum_j d*sc_j*xs_j * isum_j(q*xq) - sum_j dmin*m_j * xsum_j
// ----------------------------------------------------------------------------
FUNC(matmul_q4k_range)
    subs    x6, x5, x4
    b.le    19f
    add     x2, x2, x4, lsl #2
    lsr     x15, x3, #1
    add     x8, x15, x3, lsr #4
    madd    x7, x4, x8, x0
    // v8..v15 low halves are callee-saved: spill them before use
    sub     sp, sp, #64
    stp     d8, d9, [sp]
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    ADDR    x9, Lq4k_shifts
    ld1     {v12.4s, v13.4s, v14.4s, v15.4s}, [x9]   // hb shifts: -(0..6) -(8..14) -(16..22) -(24..30)
    movi    v30.16b, #0x0F
    movi    v31.4s, #3
11: mov     x9, x7                      // packed
    add     x10, x7, x15                // headers
    ADDR    x11, _q8_xq
    ADDR    x12, _q8_xs
    ADDR    x16, _q8_xsum
    movi    v0.16b, #0                  // S0..3 . dots
    movi    v1.16b, #0                  // S4..7 . dots
    movi    v2.16b, #0                  // min term
    mov     x13, #0
1:  // ---- header -> S_j (v8, v9), M_j*xsum (v2) ----
    ldr     s3, [x10]                   // d, dmin
    fcvtl   v3.4s, v3.4h
    ldr     d10, [x10, #4]              // 8 x b_j
    add     x17, x10, #12
    ld1r    {v11.4s}, [x17]             // hb x4
    add     x10, x10, #16
    uxtl    v10.8h, v10.8b
    uxtl    v8.4s, v10.4h               // b_0..3
    uxtl2   v9.4s, v10.8h               // b_4..7
    ushl    v16.4s, v11.4s, v12.4s
    ushl    v17.4s, v11.4s, v13.4s
    ushl    v18.4s, v11.4s, v14.4s
    ushl    v19.4s, v11.4s, v15.4s
    and     v16.16b, v16.16b, v31.16b
    and     v17.16b, v17.16b, v31.16b
    and     v18.16b, v18.16b, v31.16b
    and     v19.16b, v19.16b, v31.16b
    shl     v16.4s, v16.4s, #4
    shl     v17.4s, v17.4s, #4
    shl     v18.4s, v18.4s, #4
    shl     v19.4s, v19.4s, #4
    movi    v20.4s, #15
    and     v21.16b, v8.16b, v20.16b
    and     v22.16b, v9.16b, v20.16b
    orr     v21.16b, v21.16b, v16.16b   // sc_0..3
    orr     v22.16b, v22.16b, v17.16b   // sc_4..7
    ushr    v23.4s, v8.4s, #4
    ushr    v24.4s, v9.4s, #4
    orr     v23.16b, v23.16b, v18.16b   // m_0..3
    orr     v24.16b, v24.16b, v19.16b   // m_4..7
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    fmul    v21.4s, v21.4s, v3.s[0]     // sc*d
    fmul    v22.4s, v22.4s, v3.s[0]
    ld1     {v25.4s, v26.4s}, [x12], #32
    fmul    v8.4s, v21.4s, v25.4s       // S_0..3 = d*sc*xs
    fmul    v9.4s, v22.4s, v26.4s       // S_4..7
    fmul    v23.4s, v23.4s, v3.s[1]     // m*dmin
    fmul    v24.4s, v24.4s, v3.s[1]
    ld1     {v25.4s, v26.4s}, [x16], #32
    fmla    v2.4s, v23.4s, v25.4s
    fmla    v2.4s, v24.4s, v26.4s
    // ---- 4 packed groups = 8 sub-blocks ----
    ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x9], #64   // groups 0, 1
    movi    v4.16b, #0
    movi    v5.16b, #0
    movi    v6.16b, #0
    movi    v7.16b, #0
    and     v20.16b, v16.16b, v30.16b
    ushr    v22.16b, v16.16b, #4
    and     v21.16b, v17.16b, v30.16b
    ushr    v23.16b, v17.16b, #4
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [x11], #64
    sdot    v4.4s, v20.16b, v24.16b     // j0
    sdot    v4.4s, v21.16b, v25.16b
    sdot    v5.4s, v22.16b, v26.16b     // j1
    sdot    v5.4s, v23.16b, v27.16b
    and     v20.16b, v18.16b, v30.16b
    ushr    v22.16b, v18.16b, #4
    and     v21.16b, v19.16b, v30.16b
    ushr    v23.16b, v19.16b, #4
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [x11], #64
    sdot    v6.4s, v20.16b, v24.16b     // j2
    sdot    v6.4s, v21.16b, v25.16b
    sdot    v7.4s, v22.16b, v26.16b     // j3
    sdot    v7.4s, v23.16b, v27.16b
    addp    v4.4s, v4.4s, v5.4s
    addp    v6.4s, v6.4s, v7.4s
    addp    v4.4s, v4.4s, v6.4s
    scvtf   v4.4s, v4.4s
    fmla    v0.4s, v4.4s, v8.4s
    ld1     {v16.16b, v17.16b, v18.16b, v19.16b}, [x9], #64   // groups 2, 3
    movi    v4.16b, #0
    movi    v5.16b, #0
    movi    v6.16b, #0
    movi    v7.16b, #0
    and     v20.16b, v16.16b, v30.16b
    ushr    v22.16b, v16.16b, #4
    and     v21.16b, v17.16b, v30.16b
    ushr    v23.16b, v17.16b, #4
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [x11], #64
    sdot    v4.4s, v20.16b, v24.16b     // j4
    sdot    v4.4s, v21.16b, v25.16b
    sdot    v5.4s, v22.16b, v26.16b     // j5
    sdot    v5.4s, v23.16b, v27.16b
    and     v20.16b, v18.16b, v30.16b
    ushr    v22.16b, v18.16b, #4
    and     v21.16b, v19.16b, v30.16b
    ushr    v23.16b, v19.16b, #4
    ld1     {v24.16b, v25.16b, v26.16b, v27.16b}, [x11], #64
    sdot    v6.4s, v20.16b, v24.16b     // j6
    sdot    v6.4s, v21.16b, v25.16b
    sdot    v7.4s, v22.16b, v26.16b     // j7
    sdot    v7.4s, v23.16b, v27.16b
    addp    v4.4s, v4.4s, v5.4s
    addp    v6.4s, v6.4s, v7.4s
    addp    v4.4s, v4.4s, v6.4s
    scvtf   v4.4s, v4.4s
    fmla    v1.4s, v4.4s, v9.4s
    add     x13, x13, #256
    cmp     x13, x3
    b.lo    1b
    fadd    v0.4s, v0.4s, v1.4s
    fsub    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x2], #4
    add     x7, x7, x8
    subs    x6, x6, #1
    b.ne    11b
    ldp     d8, d9, [sp]
    ldp     d10, d11, [sp, #16]
    ldp     d12, d13, [sp, #32]
    ldp     d14, d15, [sp, #48]
    add     sp, sp, #64
19: ret

    .section __TEXT,__const
    .p2align 4
Lq4k_shifts:
    .long   0, -2, -4, -6
    .long   -8, -10, -12, -14
    .long   -16, -18, -20, -22
    .long   -24, -26, -28, -30
