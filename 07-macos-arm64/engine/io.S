// ============================================================================
// io.S — small text helpers (no printf: Darwin arm64 passes variadic args on
// the stack, so formatting is done here and written with libSystem write).
//   _put_str(fd, cstr)   _put_u64(fd, v)   _put_f2(fd, double d0)
//   _str_len(cstr) -> n  _str_eq(a, b) -> 1/0  _parse_u64(cstr) -> v
//   _parse_f32(cstr) -> s0  [-]digits[.digits] (shared/syscalls.asm parse_f32)
//   _now_ns() -> monotonic ns
// ============================================================================

#include "../kernels/macros.h"

    .text

FUNC(str_len)
    mov     x9, x0
1:  ldrb    w10, [x9], #1
    cbnz    w10, 1b
    sub     x0, x9, x0
    sub     x0, x0, #1
    ret

FUNC(str_eq)
1:  ldrb    w9, [x0], #1
    ldrb    w10, [x1], #1
    cmp     w9, w10
    b.ne    2f
    cbnz    w9, 1b
    mov     x0, #1
    ret
2:  mov     x0, #0
    ret

FUNC(parse_u64)
    mov     x9, #0
    mov     x11, #10
1:  ldrb    w10, [x0], #1
    sub     w10, w10, #'0'
    cmp     w10, #9
    b.hi    2f
    madd    x9, x9, x11, x10
    b       1b
2:  mov     x0, x9
    ret

// _parse_f32: same arithmetic as shared/syscalls.asm parse_f32 — accumulate in
// double (acc = acc*10 + d; fraction: acc += d*w, w *= 0.1), negate, round to f32.
FUNC(parse_f32)
    movi    d0, #0
    fmov    d1, #10.0
    mov     w11, #0                     // sign
    ldrb    w9, [x0]
    cmp     w9, #'-'
    b.ne    1f
    mov     w11, #1
    add     x0, x0, #1
1:  ldrb    w9, [x0]
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    2f
    fmul    d0, d0, d1
    scvtf   d2, w9
    fadd    d0, d0, d2
    add     x0, x0, #1
    b       1b
2:  ldrb    w9, [x0]
    cmp     w9, #'.'
    b.ne    4f
    add     x0, x0, #1
    ADDR    x10, Lpf_tenth
    ldr     d4, [x10]
    fmov    d3, d4                      // weight = 0.1
3:  ldrb    w9, [x0]
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    4f
    scvtf   d2, w9
    fmul    d2, d2, d3
    fadd    d0, d0, d2
    fmul    d3, d3, d4
    add     x0, x0, #1
    b       3b
4:  cbz     w11, 5f
    fneg    d0, d0
5:  fcvt    s0, d0
    ret

    .section __TEXT,__const
    .p2align 3
Lpf_tenth:
    .double 0.1
    .text

FUNC(put_str)
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x0, x1
    bl      _str_len
    mov     x2, x0
    mov     x0, x19
    mov     x1, x20
    bl      _write
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

FUNC(put_u64)
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    add     x9, sp, #47                 // digits right-to-left in [sp+16, sp+48)
    mov     x10, #10
1:  udiv    x11, x1, x10
    msub    x12, x11, x10, x1
    add     w12, w12, #'0'
    strb    w12, [x9, #-1]!
    mov     x1, x11
    cbnz    x1, 1b
    mov     x1, x9
    add     x2, sp, #47
    sub     x2, x2, x9
    bl      _write
    ldp     x29, x30, [sp], #48
    ret

// _put_f2(fd, d0 >= 0): "int.dd" rounded to 2 decimals
FUNC(put_f2)
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    mov     x9, #100
    scvtf   d1, x9
    fmul    d0, d0, d1
    fcvtas  x20, d0                     // round(v * 100)
    udiv    x1, x20, x9
    msub    x20, x1, x9, x20
    mov     x0, x19
    bl      _put_u64
    mov     x0, x19
    ADDR    x1, Ldot
    bl      _put_str
    cmp     x20, #10
    b.hs    1f
    mov     x0, x19
    ADDR    x1, Lzero
    bl      _put_str
1:  mov     x0, x19
    mov     x1, x20
    bl      _put_u64
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

FUNC(now_ns)
    mov     x0, #8                      // CLOCK_UPTIME_RAW
    b       _clock_gettime_nsec_np

    .section __TEXT,__cstring
Ldot:  .asciz "."
Lzero: .asciz "0"
