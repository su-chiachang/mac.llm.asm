// test_native.S — AArch64 / Mach-O port of 00-engine/runtime/scheduler/test_native.asm.
// Same call sequence, as a libSystem main(): page allocation, pinning, COW,
// rollback and exhaustion on a 2-block arena. Exit status 0 = pass.
#include "scheduler_abi.h"

    .section __TEXT,__const
    .p2align 3
ids:      .rept 17
          .long 11
          .endr
delta:    .long 99
    .p2align 3
values:   .rept 17
          .quad 0x1234567890abcdef
          .endr
modified: .quad 0xfedcba0987654321
ok:       .ascii "PASS native page allocation, pinning, COW, rollback and exhaustion\n"


.macro ADR_ reg, sym
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
.endm

    .text
    .globl  _main
    .p2align 2
_main:
    stp     x21, x22, [sp, #-32]!
    stp     x29, x30, [sp, #16]
    add     x29, sp, #16
    mov     w0, #2
    mov     w1, #3
    mov     w2, #32
    mov     w3, #8
    mov     w4, #8
    bl      _sb_create
    cbz     x0, Lfail
    mov     x21, x0
    mov     w1, #0                      // extend slot 0 with 15 tokens
    ADR_    x2, ids
    ADR_    x3, values
    mov     w4, #15
    bl      _sb_extend
    cbnz    w0, Lfail
    mov     x0, x21
    mov     w1, #0
    bl      _sb_publish
    cmp     w0, #15
    b.ne    Lfail
    mov     x0, x21
    mov     w1, #1
    ADR_    x2, ids
    mov     w3, #15
    bl      _sb_match
    cmp     w0, #15
    b.ne    Lfail
    mov     x0, x21                     // slot 1 shares slot 0's page
    mov     w1, #1
    mov     w2, #0
    bl      _sb_kv
    mov     x22, x0
    mov     x0, x21
    mov     w1, #0
    mov     w2, #0
    bl      _sb_kv
    cmp     x0, x22
    b.ne    Lfail
    mov     x0, x21                     // appending to the shared tail copies it
    mov     w1, #1
    ADR_    x2, delta
    ADR_    x3, modified
    mov     w4, #1
    bl      _sb_extend
    cbnz    w0, Lfail
    mov     x0, x21
    mov     w1, #1
    mov     w2, #0
    bl      _sb_kv
    cmp     x0, x22
    b.eq    Lfail
    ADR_    x12, values
    ldr     x13, [x12]
    ldr     x14, [x0]
    cmp     x13, x14
    b.ne    Lfail
    ADR_    x12, modified
    ldr     x13, [x12]
    ldr     x14, [x0, #15*8]
    cmp     x13, x14
    b.ne    Lfail
    mov     x0, x21                     // both blocks in use, cache pinned -> full
    mov     w1, #1
    ADR_    x2, ids
    mov     x3, #0
    mov     w4, #1
    bl      _sb_extend
    cmn     w0, #2                      // SB_FULL
    b.ne    Lfail
    mov     x0, x21
    mov     w1, #1
    bl      _sb_length
    cmp     w0, #16
    b.ne    Lfail
    mov     x0, x21
    mov     w1, #0
    bl      _sb_release
    mov     x0, x21
    bl      _sb_evict
    cmp     w0, #1
    b.ne    Lfail
    mov     x0, x21
    mov     w1, #1
    ADR_    x2, ids
    mov     x3, #0
    mov     w4, #1
    bl      _sb_extend
    cbnz    w0, Lfail
    mov     x0, x21
    mov     w1, #2
    mov     w2, #1
    mov     w3, #17
    bl      _sb_clone
    cbnz    w0, Lfail
    mov     x0, x21
    mov     w1, #1
    mov     w2, #9
    bl      _sb_truncate
    cbnz    w0, Lfail
    mov     x0, x21
    mov     w1, #2
    bl      _sb_release
    mov     x0, x21
    mov     w1, #1
    bl      _sb_release
    mov     x0, x21
    bl      _sb_free_blocks
    cmp     w0, #2
    b.ne    Lfail
    mov     x0, x21
    bl      _sb_destroy
    cbnz    w0, Lfail
    mov     w0, #1
    ADR_    x1, ok
    mov     x2, #67
    bl      _write
    mov     w0, #0
    b       Lexit
Lfail:
    mov     w0, #1
Lexit:
    ldp     x29, x30, [sp, #16]
    ldp     x21, x22, [sp], #32
    ret
