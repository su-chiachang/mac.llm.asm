// server.h — constants, structure offsets and assembler macros for the AArch64 /
// Mach-O port of 00-engine/runtime/http-server.
//
// Translation conventions (the sources follow the NASM files label by label):
//   rdi x0  rsi x1  rdx x2  rcx x3  r8 x4  r9 x5  rax x9 (al = w9 byte)
//   r10 x10  r11 x11  rbx x19  rbp x20  r12 x21  r13 x22  r14 x23  r15 x24
//   scratch: x12 x13 (values), x14 (LDG/STG addressing). Never live across macros
//   that name them.
// CALL/RET emulate the x86 call stack exactly: the return address is pushed on
// the stack (16-byte slots), so fall-through into another routine, jumps into
// the middle of a routine and stack resets behave as in the original. NZCV
// survives CALL/RET, so routines returning ZF keep doing so; x86 CF results use
// the ARM C flag (STC/CLC, test with b.cs/b.cc).
// SYS calls a libSystem wrapper like a raw syscall: x9 = result or -errno, and
// the argument registers x0-x2, x4, x5, x10 are preserved (x86 syscall keeps
// rdi, rsi, rdx, r8, r9, r10). x3 is the 4th argument (x86 r10).
#ifndef SERVER_H
#define SERVER_H

#define CLIENTS 48
#define BODY_MAX 65536
#define HEADER_MAX 8192
#define INPUT_MAX (BODY_MAX+2*HEADER_MAX+4)
#define MAX_GEN 2048
#define EPOLLIN 1
#define EPOLLOUT 4
#define EPOLLERR 8
#define EPOLLHUP 16
#define EPOLLRDHUP 0x2000
#define EAGAIN_N 35            // macOS errno values
#define EINTR_N 4
#define READ_REQUEST 1
#define QUEUED 2
#define INFERRING 3
#define SEND_FINAL 4
#define SEND_NEXT 5
#define SEND_CONTINUE 6

// kqueue
#define EVFILT_READ -1
#define EVFILT_WRITE -2
#define EV_ADD 0x1
#define EV_DELETE 0x2
#define EV_CLEAR 0x20

// struct Client (NASM struc offsets; pad2 holds the kqueue registration)
#define C_STATE 0
#define C_FD 4
#define C_RECEIVED 8
#define C_HEADER 16
#define C_BODY 24
#define C_CHUNK_SRC 32
#define C_CHUNK_DST 40
#define C_CHUNK_LEFT 48
#define C_CHUNK_STATE 56
#define C_EXPECT 60
#define C_KEEP 64
#define C_KQ 68
#define C_LENGTH_FIELD 72
#define C_CHUNK_FIELD 80
#define C_SCAN 88
#define C_ROUTE 96
#define C_TICKET 104
#define C_TX 112
#define C_LEFT 120
#define C_TOUCHED 128
#define C_HALF 136
#define C_PAD 140
#define C_SMALL 144
#define C_INPUT 3216
#define CLIENT_SIZE 85152      // 3216 + INPUT_MAX, rounded up to 16

// Engine ABI v1 (engine_abi.inc)
#define ABI_HEADER 16
#define ABI_BEGIN  0x1001
#define ABI_NEXT   0x1002
#define ABI_CANCEL 0x1003
#define ABI_READY  0x1101
#define ABI_TOKEN  0x1102
#define ABI_END    0x1103
#define ABI_ACK    0x1104
#define ABI_ERROR  0x1105
#define ABI_MAX_PROMPT 131072
#define ABI_MAX_PIECE 4096

// JSON node
#define J_TYPE 0
#define J_NEXT 8
#define J_DATA 16
#define J_LEN  24
#define J_SIZE 32
#define JSON_NODES 8192

.macro CALL f
    adr     x30, Lr\@
    str     x30, [sp, #-16]!
    b       \f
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
    cmp     xzr, xzr                // C = 1
.endm
.macro CLC
    cmn     xzr, xzr                // C = 0
.endm
.macro ADRG r, s
    adrp    \r, \s@PAGE
    add     \r, \r, \s@PAGEOFF
.endm
.macro LDG r, s
    adrp    x14, \s@PAGE
    ldr     \r, [x14, \s@PAGEOFF]
.endm
.macro STG r, s
    adrp    x14, \s@PAGE
    str     \r, [x14, \s@PAGEOFF]
.endm
.macro MOVI r, v
    movz    \r, #((\v) & 0xffff)
    movk    \r, #(((\v) >> 16) & 0xffff), lsl #16
.endm
.macro BSS name, size
    .zerofill __DATA,__bss,\name,\size,4
.endm
.macro CLIENTS_END r                // clobbers x13
    ADRG    \r, clients
    MOVI    x13, (CLIENTS*CLIENT_SIZE)
    add     \r, \r, x13
.endm
.macro CLIENT_NEXT r                // clobbers x13
    MOVI    x13, CLIENT_SIZE
    add     \r, \r, x13
.endm

// rep movsb: x3 bytes from x1 to x0 (both advance, x3 = 0 after)
.macro REP_MOVSB
    cbz     x3, Lme\@
Lml\@:
    ldrb    w12, [x1], #1
    strb    w12, [x0], #1
    subs    x3, x3, #1
    b.ne    Lml\@
Lme\@:
.endm

// put: append a compile-time string (C escapes) at x0. Clobbers x1, x3, x12.
.macro PUT s
    .pushsection __TEXT,__const
Lp\@:
    .ascii  "\s"
Lpe\@:
    .popsection
    ADRG    x1, Lp\@
    mov     x3, #(Lpe\@ - Lp\@)
Lpl\@:
    ldrb    w12, [x1], #1
    strb    w12, [x0], #1
    subs    x3, x3, #1
    b.ne    Lpl\@
.endm

.macro SYS fn, wide=0
    stp     x0, x1, [sp, #-64]!
    stp     x2, x4, [sp, #16]
    stp     x5, x10, [sp, #32]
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
    ldp     x5, x10, [sp, #32]
    ldp     x2, x4, [sp, #16]
    ldp     x0, x1, [sp], #64
.endm

#endif
