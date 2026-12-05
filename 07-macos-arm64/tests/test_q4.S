// ============================================================================
// test_q4.S — AArch64 port of 01-qwen3-inference/test_q4.asm (same protocol),
// checked by the unchanged scripts/test_q4.py --bin 07-macos-arm64/build/test_q4
//
// stdin : u64 M, K, split, wtype (0 = Q8_0 fp16 scales, 1 = Q4_0, 2 = Q4_K);
//         K f32 x; M rows
// stdout: M f32 (rows 0..M), M f32 (0..split + split..M), K/32 f32 xs,
//         K/32 f32 xsum, K int8 xq, [Q4_0 only] M*K f32 dequantized rows
// ============================================================================

#include "../kernels/macros.h"

    .text

// Lio_all(fd, buf, len, is_write)
Lio_all:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
1:  cbz     x21, 3f
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    cbnz    x22, 2f
    bl      _read
    b       4f
2:  bl      _write
4:  cmp     x0, #0
    b.le    3f
    add     x20, x20, x0
    sub     x21, x21, x0
    b       1b
3:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

.macro OUT ptrreg, lenreg
    mov     x0, #1
    mov     x1, \ptrreg
    mov     x2, \lenreg
    mov     x3, #1
    bl      Lio_all
.endm

    .globl _main
    .p2align 2
_main:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]

    mov     x0, #0
    ADDR    x1, hdr
    mov     x2, #32
    mov     x3, #0
    bl      Lio_all
    ADDR    x9, hdr
    ldp     x19, x20, [x9]              // M, K
    ldp     x21, x22, [x9, #16]         // split, wtype
    lsr     x9, x20, #1
    add     x23, x9, x20, lsr #4        // Q4 row stride K/2 + K/16
    add     x9, x20, x20, lsr #4        // Q8_0 (wtype 0, fp16 scales): K + K/16
    cmp     x22, #0
    csel    x23, x9, x23, eq
    ADDR    x24, inbuf                  // x
    add     x25, x24, x20, lsl #2       // W
    mul     x9, x19, x23
    add     x2, x9, x20, lsl #2
    mov     x0, #0
    mov     x1, x24
    mov     x3, #0
    bl      Lio_all

    mov     x0, x24
    mov     x1, x20
    bl      _quantize_x_q8_0
    mov     x0, #1
    bl      _matmul_set_fp16
    mov     x0, x22
    bl      _matmul_set_wq4

    // one call, rows 0..M -> out1
    mov     x0, x25
    mov     x1, x24
    ADDR    x2, out1
    mov     x3, x20
    mov     x4, #0
    mov     x5, x19
    bl      _matmul_q8_0_range
    // two calls: 0..split, split..M -> out2
    mov     x0, x25
    mov     x1, x24
    ADDR    x2, out2
    mov     x3, x20
    mov     x4, #0
    mov     x5, x21
    bl      _matmul_q8_0_range
    mov     x0, x25
    mov     x1, x24
    ADDR    x2, out2
    mov     x3, x20
    mov     x4, x21
    mov     x5, x19
    bl      _matmul_q8_0_range
    mov     x0, #0
    bl      _matmul_set_wq4

    lsl     x26, x19, #2                // M * 4
    ADDR    x9, out1
    OUT     x9, x26
    ADDR    x9, out2
    OUT     x9, x26
    lsr     x26, x20, #3                // K/32 * 4
    ADDR    x9, _q8_xs
    OUT     x9, x26
    ADDR    x9, _q8_xsum
    OUT     x9, x26
    ADDR    x9, _q8_xq
    OUT     x9, x20

    cmp     x22, #1
    b.ne    9f
    // dequantize every row into dq, then write M*K f32
    mov     x26, #0
    ADDR    x21, dq                     // split no longer needed
1:  cmp     x26, x19
    b.hs    2f
    madd    x0, x26, x23, x25
    mul     x9, x26, x20
    add     x1, x21, x9, lsl #2
    mov     x2, x20
    bl      _dequant_row_q4_0
    add     x26, x26, #1
    b       1b
2:  mul     x9, x19, x20
    lsl     x26, x9, #2
    OUT     x21, x26

9:  mov     w0, #0
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

    .zerofill __DATA,__bss,hdr,32,4
    .zerofill __DATA,__bss,out1,4096,6
    .zerofill __DATA,__bss,out2,4096,6
    .zerofill __DATA,__bss,inbuf,(4 << 20),6
    .zerofill __DATA,__bss,dq,(16 << 20),6
