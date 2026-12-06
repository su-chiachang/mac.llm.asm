// ============================================================================
// test_sample.S — _sample_top_p driver, checked by tests/test_sample.py.
// stdin : repeated cases, each [u64 vocab][u64 seed][u64 draws][f32 temp]
//         [f32 topp][vocab f32 logits]; vocab = 0 ends the input
// stdout: per case [draws u32 tokens][u64 final rng state][vocab f32 probs]
// ============================================================================

#include "../kernels/macros.h"

#define VMAX 160000

    .text
// Lio(fd x0, buf x1, len x2, write x3): full read / write, exits 1 on short read
Lio:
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
    b.le    5f
    add     x20, x20, x0
    sub     x21, x21, x0
    b       1b
3:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
5:  mov     w0, #1
    bl      __exit

    .globl _main
    .p2align 2
_main:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
Lcase:
    mov     x0, #0
    ADDR    x1, hdr
    mov     x2, #8
    mov     x3, #0
    bl      Lio
    ADDR    x9, hdr
    ldr     x19, [x9]                   // vocab
    cbz     x19, Ldone
    mov     x0, #0
    add     x1, x9, #8
    mov     x2, #24                     // seed, draws, temp, topp
    mov     x3, #0
    bl      Lio
    mov     x0, #0
    ADDR    x1, logits
    lsl     x2, x19, #2
    mov     x3, #0
    bl      Lio
    ADDR    x9, hdr
    ldr     x20, [x9, #16]              // draws
    mov     x21, #0
    ADDR    x22, toks
1:  cmp     x21, x20
    b.hs    2f
    ADDR    x0, logits
    ADDR    x1, probs
    mov     x2, x19
    ADDR    x9, hdr
    ldr     s0, [x9, #24]
    ldr     s1, [x9, #28]
    add     x3, x9, #8                  // &rng (seed slot)
    bl      _sample_top_p
    str     w0, [x22, x21, lsl #2]
    add     x21, x21, #1
    b       1b
2:  mov     x0, #1
    mov     x1, x22
    lsl     x2, x20, #2
    mov     x3, #1
    bl      Lio
    mov     x0, #1
    ADDR    x1, hdr
    add     x1, x1, #8
    mov     x2, #8
    mov     x3, #1
    bl      Lio
    mov     x0, #1
    ADDR    x1, probs
    lsl     x2, x19, #2
    mov     x3, #1
    bl      Lio
    b       Lcase
Ldone:
    mov     w0, #0
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

    .zerofill __DATA,__bss,hdr,32,4
    .zerofill __DATA,__bss,logits,VMAX*4,4
    .zerofill __DATA,__bss,probs,VMAX*4,4
    .zerofill __DATA,__bss,toks,4096*4,4
