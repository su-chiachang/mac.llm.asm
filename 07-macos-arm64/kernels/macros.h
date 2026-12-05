// macros.h — shared assembler macros for the AArch64 Mach-O kernels.
// Darwin arm64 assembly: ';' starts a comment, so use '//' comments and
// assembler macros (not cpp multi-statement macros).
#ifndef LLM_ASM_MACROS_H
#define LLM_ASM_MACROS_H

// FUNC(name): exported, 4-byte aligned function label _name
#define FUNC(n) mkfunc n

.macro mkfunc name
    .globl _\name
    .p2align 2
_\name:
.endm

// ADDR reg, sym: reg = &sym (page + offset, position independent)
.macro ADDR reg, sym
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
.endm

#endif
