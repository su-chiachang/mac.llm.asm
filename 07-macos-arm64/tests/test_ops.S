// ============================================================================
// test_ops.S — kernels not covered by test_math / test_q4: softmax, RoPE
// (compute_rope_cs + rope_apply), vec_add, argmax, dot_f32, saxpy_f32.
// Checked by tests/test_ops.py against NumPy.
//
// stdin : [256 f32 softmax][512 f32 rope vec (4 heads x 128)][u64 pos]
//         [64 f32 a][64 f32 b][1000 f32 argmax][128 f32 p][128 f32 q][f32 alpha]
// stdout: [256 softmax][64 cos][64 sin][512 rope][64 a+b][u64 argmax]
//         [f32 dot(p,q)][128 q + alpha*p]
// ============================================================================

#include "../kernels/macros.h"

// ragged block (any n, canary float after each buffer):
//   stdin += [270 f32 softmax segs n=1,3,5,257 each + 1 canary]
//            [8 f32 gate(7)+canary][7 f32 up][8 f32 a(7)+canary][7 f32 b]
//            [131 f32 p][131 f32 q][8 f32 dst(7)+canary][7 f32 src][f32 alpha]
//   stdout += [270 softmax segs][8 silu][8 add][f32 dot][8 saxpy]
#define IN_BYTES (1024 + 2048 + 8 + 256 + 256 + 4000 + 512 + 512 + 4 + RAG_BYTES)
#define RAG_BYTES (1080 + 32 + 28 + 32 + 28 + 524 + 524 + 32 + 28 + 4)

    .text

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

    .globl _main
    .p2align 2
_main:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp

    mov     x0, #0
    ADDR    x1, in_sm
    mov     x2, #IN_BYTES
    mov     x3, #0
    bl      Lio_all

    ADDR    x0, in_sm
    mov     x1, #256
    bl      _softmax

    ADDR    x0, inv_freq
    mov     x1, #128
    ADDR    x9, f_theta
    ldr     s0, [x9]
    bl      _init_rope_freqs
    ADDR    x0, out_cos
    ADDR    x1, out_sin
    ADDR    x2, inv_freq
    mov     x3, #64
    ADDR    x9, in_pos
    ldr     x4, [x9]
    bl      _compute_rope_cs
    ADDR    x0, in_rope
    ADDR    x1, out_cos
    ADDR    x2, out_sin
    mov     x3, #4
    mov     x4, #128
    bl      _rope_apply

    ADDR    x0, in_a
    ADDR    x1, in_b
    mov     x2, #64
    bl      _vec_add

    ADDR    x0, in_am
    mov     x1, #1000
    bl      _argmax_f32
    ADDR    x9, out_am
    str     x0, [x9]

    ADDR    x0, in_p
    ADDR    x1, in_q
    mov     x2, #128
    bl      _dot_f32
    ADDR    x9, out_dot
    str     s0, [x9]

    ADDR    x0, in_q
    ADDR    x1, in_p
    mov     x2, #128
    ADDR    x9, in_alpha
    ldr     s0, [x9]
    bl      _saxpy_f32

    // ---- ragged lengths ----
    ADDR    x0, r_sm
    mov     x1, #1
    bl      _softmax
    ADDR    x0, r_sm
    add     x0, x0, #8
    mov     x1, #3
    bl      _softmax
    ADDR    x0, r_sm
    add     x0, x0, #24
    mov     x1, #5
    bl      _softmax
    ADDR    x0, r_sm
    add     x0, x0, #48
    mov     x1, #257
    bl      _softmax
    ADDR    x0, r_gate
    ADDR    x1, r_up
    mov     x2, #7
    bl      _silu_mul
    ADDR    x0, r_a
    ADDR    x1, r_b
    mov     x2, #7
    bl      _vec_add
    ADDR    x0, r_p
    ADDR    x1, r_q
    mov     x2, #131
    bl      _dot_f32
    ADDR    x9, r_dot
    str     s0, [x9]
    ADDR    x0, r_dst
    ADDR    x1, r_src
    mov     x2, #7
    ADDR    x9, r_alpha
    ldr     s0, [x9]
    bl      _saxpy_f32

    WRITE_OUT in_sm, 1024
    WRITE_OUT out_cos, 256
    WRITE_OUT out_sin, 256
    WRITE_OUT in_rope, 2048
    WRITE_OUT in_a, 256
    WRITE_OUT out_am, 8
    WRITE_OUT out_dot, 4
    WRITE_OUT in_q, 512
    WRITE_OUT r_sm, 1080
    WRITE_OUT r_gate, 32
    WRITE_OUT r_a, 32
    WRITE_OUT r_dot, 4
    WRITE_OUT r_dst, 32

    mov     w0, #0
    ldp     x29, x30, [sp], #16
    ret

    .section __TEXT,__const
    .p2align 2
f_theta: .float 1000000.0

    .section __DATA,__data
    .p2align 6
in_sm:    .space 1024
in_rope:  .space 2048
in_pos:   .space 8
in_a:     .space 256
in_b:     .space 256
in_am:    .space 4000
in_p:     .space 512
in_q:     .space 512
in_alpha: .space 4
r_sm:     .space 1080
r_gate:   .space 32
r_up:     .space 28
r_a:      .space 32
r_b:      .space 28
r_p:      .space 524
r_q:      .space 524
r_dst:    .space 32
r_src:    .space 28
r_alpha:  .space 4
r_dot:    .space 4
    .p2align 6
out_cos:  .space 256
out_sin:  .space 256
out_am:   .space 8
out_dot:  .space 4
    .p2align 3
inv_freq: .space 512
