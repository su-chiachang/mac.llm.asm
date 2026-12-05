// ============================================================================
// test_math.S — AArch64 port of 01-qwen3-inference/test_math.asm.
// Same stdin/stdout byte protocol, so the unchanged scripts/test_math.py
// checks it:  python3 scripts/test_math.py 07-macos-arm64/build/test_math
//
//   stdin : [64 f32 exp][64 f32 sincos][128 f32 x + 128 f32 w rmsnorm]
//           [64 f32 gate + 64 f32 up][160 f32 x][8x180 B Q8_0 v1][8x170 B Q8_0 v2]
//   stdout: [64 exp][64 sin][64 cos][64 f64 rope][128 rms][64 silu][8 mm v1][8 mm v2]
// I/O via libSystem read/write (Darwin syscall numbers are not a stable ABI).
// ============================================================================

#include "../kernels/macros.h"

#define IN_TOTAL_BYTES (2048 + 640 + 1440 + 1360)

    .text

// io_all(fn x19-selected): x0 = fd, x1 = buf, x2 = len, x3 = 0 read / 1 write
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

.macro WRITE_OUT sym, len
    mov     x0, #1
    ADDR    x1, \sym
    mov     x2, #\len
    mov     x3, #1
    bl      Lio_all
.endm

.macro MATMUL wsym, osym, r0, r1
    ADDR    x0, \wsym
    ADDR    x1, in_mm_x
    ADDR    x2, \osym
    mov     x3, #160
    mov     x4, #\r0
    mov     x5, #\r1
    bl      _matmul_q8_0_range
.endm

    .globl _main
    .p2align 2
_main:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]

    mov     x0, #0
    ADDR    x1, in_exp
    mov     x2, #IN_TOTAL_BYTES
    mov     x3, #0
    bl      Lio_all

    // 1. exp: 16 x 4 lanes
    ADDR    x19, in_exp
    ADDR    x20, out_exp
    mov     x10, #16                    // _fast_expf_x4 clobbers only x9
1:  ld1     {v0.4s}, [x19], #16
    bl      _fast_expf_x4
    st1     {v0.4s}, [x20], #16
    subs    x10, x10, #1
    b.ne    1b

    // 2. sincosf on 64 floats
    mov     x19, #0
2:  ADDR    x9, in_sc
    ldr     s0, [x9, x19, lsl #2]
    bl      _fast_sincosf
    ADDR    x9, out_sin
    str     s0, [x9, x19, lsl #2]
    ADDR    x9, out_cos
    str     s1, [x9, x19, lsl #2]
    add     x19, x19, #1
    cmp     x19, #64
    b.lo    2b

    // 3. init_rope_freqs(out_rope, 128, 1e6)
    ADDR    x0, out_rope
    mov     x1, #128
    ADDR    x9, f_consts
    ldr     s0, [x9]
    bl      _init_rope_freqs

    // 4. rmsnorm(out_rms, x, w, 128, 1e-6)
    ADDR    x0, out_rms
    ADDR    x1, in_rms_x
    ADDR    x2, in_rms_w
    mov     x3, #128
    ADDR    x9, f_consts
    ldr     s0, [x9, #4]
    bl      _rmsnorm

    // 5. silu_mul(gate, up, 64) in place
    ADDR    x0, in_gate
    ADDR    x1, in_up
    mov     x2, #64
    bl      _silu_mul

    // 6. Q8_0 matmul, rows 0..5 then 5..8, v1 then v2
    ADDR    x0, in_mm_x
    mov     x1, #160
    bl      _quantize_x_q8_0
    mov     x0, #0
    bl      _matmul_set_fp16
    MATMUL  in_mm_w, out_mm, 0, 5
    MATMUL  in_mm_w, out_mm, 5, 8
    mov     x0, #1
    bl      _matmul_set_fp16
    MATMUL  in_mm_w16, out_mm16, 0, 5
    MATMUL  in_mm_w16, out_mm16, 5, 8

    WRITE_OUT out_exp, 256
    WRITE_OUT out_sin, 256
    WRITE_OUT out_cos, 256
    WRITE_OUT out_rope, 512
    WRITE_OUT out_rms, 512
    WRITE_OUT in_gate, 256
    WRITE_OUT out_mm, 32
    WRITE_OUT out_mm16, 32

    mov     w0, #0
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .section __TEXT,__const
    .p2align 2
f_consts:
    .float  1000000.0, 1.0e-6

    .section __DATA,__data
    .p2align 6
in_exp:    .space 256
in_sc:     .space 256
in_rms_x:  .space 512
in_rms_w:  .space 512
in_gate:   .space 256
in_up:     .space 256
in_mm_x:   .space 640
in_mm_w:   .space 1440
in_mm_w16: .space 1360
    .p2align 6
out_exp:   .space 256
out_sin:   .space 256
out_cos:   .space 256
out_rope:  .space 512
out_rms:   .space 512
out_mm:    .space 32
out_mm16:  .space 32
