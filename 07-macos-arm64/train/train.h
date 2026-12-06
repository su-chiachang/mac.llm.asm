// train.h — shared constants and assembler macros for the AArch64 / Mach-O port
// of 03-minigpt-train (Phase 3 Mini-GPT trainer). Every .S file of the port
// includes this header. It replaces train_constants.inc + shared/constants.inc.
//
// ============================================================================
// TRANSLATION CONVENTIONS (every file follows the NASM source label by label)
// ============================================================================
// General registers (fixed map, identical in every file, so cross-file calls
// keep the x86 SysV-style contract of the original):
//   rdi x0   rsi x1   rdx x2   rcx x3   r8 x4    r9 x5    rax x9
//   r10 x10  r11 x11  rbx x19  rbp x20  r12 x21  r13 x22  r14 x23  r15 x24
//   32-bit ops (eax ...) -> w registers (they zero-extend exactly like x86).
//   Scratch: x12 x13 (values), x14 (address register of LDG/STG), x15, x16, x17.
//   They are never live across CALL/SYS or across a macro that uses them.
//   x29/x30 are not general registers here; x18 is reserved by Darwin.
// Vector registers: ymmN = { vN (lanes 0..3), v(N+16) (lanes 4..7) }.
//   So xmmN = vN, scalar ss/sd operands of xmmN are sN/dN.
//   AVX2 8-lane op on ymmN -> the same NEON op on vN and v(N+16).
//   vfmadd231ps a,b,c (a += b*c) -> fmla a.4s, b.4s, c.4s (fused, same rounding).
//   vfmadd213ps a,b,c (a = b*a + c) / vfmadd132ps a,b,c (a = a*c + b) need care
//   (copy to a scratch v register when the destination is also a multiplicand).
//   Horizontal sums must keep the x86 association order.
// Calls: CALL/RET emulate the x86 call stack exactly (return address pushed on
//   the stack in a 16-byte slot), so fall-through, tail jumps into other
//   routines and jumps into the middle of routines behave as in the original.
//   NZCV survives CALL/RET: routines returning ZF keep doing so; routines
//   returning x86 CF use the ARM C flag (STC / CLC, test with b.cs / b.cc;
//   NOTE that after `cmp a, b` x86 CF ("below") is ARM b.lo, not b.cs).
//   Indirect call: CALLR reg.  push/pop: PUSH/POP (16-byte slots).
//   sp must stay 16-byte aligned at every instruction that uses it as a base.
// Exported routines keep their NASM names (no leading underscore) and are
//   declared with `.globl name`; asm-to-asm calls across objects just work.
// libSystem: SYS fn[, wide] calls a libSystem function like a raw syscall:
//   arguments in x0..x5 (x86 rdi, rsi, rdx, r10->x3, r8->x4, r9->x5),
//   result in x9 = value or -errno (x86 syscall convention), and it preserves
//   x0-x5, x10, x11 and ALL vector registers (x86 syscall keeps everything
//   except rax/rcx/r11). wide=1 for 64-bit results (read, write, mmap ...).
//   Variadic C functions (open, fcntl, ioctl) take their variadic arguments on
//   the stack on Darwin arm64 — do not pass them via SYS.
// Labels: NASM local labels (.foo) become L<function>_foo (assembler-local).
// Immediates: cmp/add/sub take 0..4095 (optionally lsl #12); logical
//   immediates must be bitmask-encodable; else materialize with MOVI / MOVQ.
//   tbz/tbnz reach only +-32 KiB, cbz/b.cond +-1 MiB.
// ============================================================================
#ifndef TRAIN_H
#define TRAIN_H

// ---- from shared/constants.inc (only what Phase 3 uses) ----
#define MAX_THREADS         64
#define WORKER_STACK_SIZE   65536
#define STAT_SIZE           144     // Linux struct stat (sys_fstat emulates it)
#define STAT_ST_SIZE        48

// ---- train_constants.inc ----
#define SGEMM_BETA_ZERO     0
#define SGEMM_BETA_ONE      1
#define SGEMM_TRANS_A       2

#define CKPT_MAGIC          0x54504741      // "AGPT"
#define CKPT_VERSION        1
#define CKPT_HDR_SIZE       64
#define CKPT_VOCAB_SIZE_B   512

#define CHDR_MAGIC          0
#define CHDR_VERSION        4
#define CHDR_VOCAB          8
#define CHDR_DIM            12
#define CHDR_LAYERS         16
#define CHDR_HEADS          20
#define CHDR_HIDDEN         24
#define CHDR_SEQ            28
#define CHDR_STEP           32
#define CHDR_N_PARAMS       40
#define CHDR_RMS_EPS        48
#define CHDR_ROPE_THETA     52

#define TRN_VOCAB           0
#define TRN_DIM             8
#define TRN_LAYERS          16
#define TRN_HEADS           24
#define TRN_HEAD_DIM        32
#define TRN_HIDDEN          40
#define TRN_SEQ             48
#define TRN_BATCH           56
#define TRN_BT              64
#define TRN_N_PARAMS        72
#define TRN_LAYER_PARAMS    80
#define TRN_RMS_EPS         88
#define TRN_ROPE_THETA      92
#define TRN_ATT_SCALE       96
#define TRN_GRAD_CLIP       100
#define TRN_LR_MAX          104
#define TRN_WD              108
#define TRN_STEPS           112
#define TRN_WARMUP          120
#define TRN_CUR_STEP        128
#define TRN_SAMPLE_ONLY     136
#define TRN_PARAM_ARENA     144
#define TRN_PARAM_ARENA_SZ  152
#define TRN_PARAMS          160
#define TRN_GRADS           168
#define TRN_OPT_M           176
#define TRN_OPT_V           184
#define TRN_B1_POW          192
#define TRN_B2_POW          200
#define TRN_ACT_ARENA       208
#define TRN_ACT_ARENA_SZ    216
#define TRN_BUF_LAYER_X     224
#define TRN_BUF_LACT        232
#define TRN_LACT_STRIDE     240
#define TRN_OFF_LN1_OUT     248
#define TRN_OFF_LN1_INV     256
#define TRN_OFF_Q           264
#define TRN_OFF_K           272
#define TRN_OFF_V           280
#define TRN_OFF_PROBS       288
#define TRN_OFF_ATT_OUT     296
#define TRN_OFF_X_MID       304
#define TRN_OFF_LN2_OUT     312
#define TRN_OFF_LN2_INV     320
#define TRN_OFF_GATE        328
#define TRN_OFF_UP          336
#define TRN_OFF_ACT         344
#define TRN_BUF_FINAL_OUT   352
#define TRN_BUF_FINAL_INV   360
#define TRN_BUF_LOGITS      368
#define TRN_BUF_LOSSES      376
#define TRN_BUF_WT          384
#define TRN_BUF_DX          392
#define TRN_BUF_DTMP        400
#define TRN_BUF_DQ          408
#define TRN_BUF_DK          416
#define TRN_BUF_DV          424
#define TRN_BUF_DGATE       432
#define TRN_BUF_DUP         440
#define TRN_BUF_DACT        448
#define TRN_BUF_INV_FREQ    456
#define TRN_BUF_ROPE_COS    464
#define TRN_BUF_ROPE_SIN    472
#define TRN_BUF_BATCH_X     480
#define TRN_BUF_BATCH_Y     488
#define TRN_BUF_SAMPLE_P    496
#define TRN_POFF_LAYERS     504
#define TRN_POFF_FINAL_LN   512
#define TRN_POFF_LM_HEAD    520
#define TRN_LOFF_LN1        528
#define TRN_LOFF_WQ         536
#define TRN_LOFF_WK         544
#define TRN_LOFF_WV         552
#define TRN_LOFF_WO         560
#define TRN_LOFF_LN2        568
#define TRN_LOFF_WGATE      576
#define TRN_LOFF_WUP        584
#define TRN_LOFF_WDOWN      592
#define TRN_DATA_SIZE       608
#define TRN_TOK_IDS         616
#define TRN_TRAIN_LEN       624
#define TRN_VAL_LEN         632
#define TRN_RNG             640
#define TRN_LAST_LOSS       648
#define TRN_LAST_GNORM      652
#define TRN_LAST_LR         656
#define TRN_ID_TO_BYTE      672
#define TRN_BYTE_TO_ID      928
#define TRN_SIZE            1216

// ============================================================================
// Macros
// ============================================================================
.macro CALL f
    adr     x30, Lr\@
    str     x30, [sp, #-16]!
    b       \f
Lr\@:
.endm
.macro CALLR r                          // call through a register (not x30)
    adr     x30, Lr\@
    str     x30, [sp, #-16]!
    br      \r
Lr\@:
.endm
.macro RET
    ldr     x30, [sp], #16
    ret
.endm
.macro PUSH r
    str     \r, [sp, #-16]!
.endm
.macro POP r
    ldr     \r, [sp], #16
.endm
.macro STC
    cmp     xzr, xzr                    // C = 1
.endm
.macro CLC
    cmn     xzr, xzr                    // C = 0
.endm
.macro ADRG r, s                        // r = &s
    adrp    \r, \s@PAGE
    add     \r, \r, \s@PAGEOFF
.endm
.macro LDG r, s                         // r = [s]   (uses x14; s naturally aligned)
    adrp    x14, \s@PAGE
    ldr     \r, [x14, \s@PAGEOFF]
.endm
.macro STG r, s                         // [s] = r   (uses x14)
    adrp    x14, \s@PAGE
    str     \r, [x14, \s@PAGEOFF]
.endm
.macro MOVI r, v                        // 32-bit constant
    movz    \r, #((\v) & 0xffff)
    movk    \r, #(((\v) >> 16) & 0xffff), lsl #16
.endm
.macro MOVQ r, v                        // 64-bit constant into an x register
    movz    \r, #((\v) & 0xffff)
    movk    \r, #(((\v) >> 16) & 0xffff), lsl #16
    movk    \r, #(((\v) >> 32) & 0xffff), lsl #32
    movk    \r, #(((\v) >> 48) & 0xffff), lsl #48
.endm
// zero-initialised storage; align is a power of two (default 16 bytes)
.macro BSS name, size, align=4
    .zerofill __DATA,__bss,\name,\size,\align
.endm
// rep movsb: x3 bytes from x1 to x0 (both advance, x3 = 0 after). Uses x12.
.macro REP_MOVSB
    cbz     x3, Lme\@
Lml\@:
    ldrb    w12, [x1], #1
    strb    w12, [x0], #1
    subs    x3, x3, #1
    b.ne    Lml\@
Lme\@:
.endm
// rep stosb: x3 bytes of w9 at x0 (x0 advances, x3 = 0 after)
.macro REP_STOSB
    cbz     x3, Lse\@
Lsl\@:
    strb    w9, [x0], #1
    subs    x3, x3, #1
    b.ne    Lsl\@
Lse\@:
.endm
// Save / restore every vector register (512 bytes of stack).
.macro SAVEV
    stp     q0, q1, [sp, #-512]!
    stp     q2, q3, [sp, #32]
    stp     q4, q5, [sp, #64]
    stp     q6, q7, [sp, #96]
    stp     q8, q9, [sp, #128]
    stp     q10, q11, [sp, #160]
    stp     q12, q13, [sp, #192]
    stp     q14, q15, [sp, #224]
    stp     q16, q17, [sp, #256]
    stp     q18, q19, [sp, #288]
    stp     q20, q21, [sp, #320]
    stp     q22, q23, [sp, #352]
    stp     q24, q25, [sp, #384]
    stp     q26, q27, [sp, #416]
    stp     q28, q29, [sp, #448]
    stp     q30, q31, [sp, #480]
.endm
.macro RESTV
    ldp     q2, q3, [sp, #32]
    ldp     q4, q5, [sp, #64]
    ldp     q6, q7, [sp, #96]
    ldp     q8, q9, [sp, #128]
    ldp     q10, q11, [sp, #160]
    ldp     q12, q13, [sp, #192]
    ldp     q14, q15, [sp, #224]
    ldp     q16, q17, [sp, #256]
    ldp     q18, q19, [sp, #288]
    ldp     q20, q21, [sp, #320]
    ldp     q22, q23, [sp, #352]
    ldp     q24, q25, [sp, #384]
    ldp     q26, q27, [sp, #416]
    ldp     q28, q29, [sp, #448]
    ldp     q30, q31, [sp, #480]
    ldp     q0, q1, [sp], #512
.endm
// libSystem call with x86 syscall semantics (see conventions above).
.macro SYS fn, wide=0
    SAVEV
    stp     x0, x1, [sp, #-64]!
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x10, x11, [sp, #48]
    bl      _\fn
    .if \wide
    mov     x9, x0
    .else
    sxtw    x9, w0
    .endif
    cmn     x9, #1
    b.ne    Lsy\@
    bl      ___error
    ldrsw   x9, [x0]
    neg     x9, x9
Lsy\@:
    ldp     x10, x11, [sp, #48]
    ldp     x4, x5, [sp, #32]
    ldp     x2, x3, [sp, #16]
    ldp     x0, x1, [sp], #64
    RESTV
.endm

// BYTE_TO_TOKEN wOut, xIndex : resolve a byte with the vocabulary tables in
// g_trn (x19 = rbx). Unknown bytes map to token zero. Uses x12, x13.
.macro BYTE_TO_TOKEN out, idx
    add     x12, x19, \idx
    ldrb    \out, [x12, #TRN_BYTE_TO_ID]
    ldr     x13, [x19, #TRN_VOCAB]
    cmp     \out, w13
    b.lo    Lbt\@
    mov     \out, #0
Lbt\@:
.endm

#endif
