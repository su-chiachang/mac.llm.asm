// sys.S — AArch64 / Mach-O translation of the shared helpers the Phase 3
// trainer imports from shared/syscalls.asm and shared/math.asm (default
// AVX2 + FMA build: SSE2=0, AVX1=0).
//
// Every routine keeps the x86 contract through the fixed register map of
// train.h (rdi x0, rsi x1, rdx x2, rcx x3, r8 x4, r9 x5, rax x9, r10 x10,
// r11 x11, rbx x19, r12..r15 x21..x24; ymmN = {vN, v(N+16)}), is entered with
// CALL and leaves with RET.
//
// OS adaptation: the raw Linux syscalls become libSystem calls through SYS
// (result in x9 = value or -errno, like the x86 syscall). open() is variadic
// on Darwin arm64 and is called through the local SYS_OPEN macro instead.
//
// Scratch: x12..x17 may be clobbered by any routine here (train.h: never live
// across CALL). Vector scratch only ever comes from the clobber set of the
// x86 original (a VEX op writing xmmN also clobbers the upper half of ymmN,
// i.e. v(N+16)).

#include "train.h"

// Linux values kept in the emulated registers after the call (x86 leaves
// them in rdi/rdx/r10); the macOS values are what libSystem receives.
#define LNX_AT_FDCWD            -100
#define LNX_O_WRONLY_CREAT_TR   0x241
#define LNX_MODE_0644           0644
#define LNX_CLOCK_MONOTONIC     1
#define LNX_MAP_PRIVATE         0x02
#define LNX_MAP_PRIV_ANON       0x22

#define MAC_O_RDONLY            0x0000
#define MAC_O_WRONLY_CREAT_TR   0x0601      // O_WRONLY 1 | O_CREAT 0x200 | O_TRUNC 0x400
#define MAC_CLOCK_MONOTONIC     6
#define MAC_PROT_READ           1
#define MAC_PROT_RW             3
#define MAC_MAP_PRIVATE         0x0002
#define MAC_MAP_PRIV_ANON       0x1002      // MAP_PRIVATE | MAP_ANON
#define MAC_SC_NPROCESSORS_ONLN 58
#define MAC_STAT_ST_SIZE        96          // offsetof(struct stat, st_size), 144-byte struct

// ----------------------------------------------------------------------------
// SYS_OPEN macflags : x9 = open(x1 = path, macflags, mode = x10)  (or -errno)
// Same register discipline as SYS (preserves x0-x5, x10, x11 and all vector
// registers). The variadic mode argument goes on the stack ([sp] at the bl).
// ----------------------------------------------------------------------------
.macro SYS_OPEN macflags
    SAVEV
    stp     x0, x1, [sp, #-64]!
    stp     x2, x3, [sp, #16]
    stp     x4, x5, [sp, #32]
    stp     x10, x11, [sp, #48]
    sub     sp, sp, #16
    str     x10, [sp]                   // variadic mode (int, in a 64-bit slot)
    mov     x0, x1                      // path
    mov     w1, #\macflags
    bl      _open
    add     sp, sp, #16
    sxtw    x9, w0
    cmn     x9, #1
    b.ne    Lso\@
    bl      ___error
    ldrsw   x9, [x0]
    neg     x9, x9
Lso\@:
    ldp     x10, x11, [sp, #48]
    ldp     x4, x5, [sp, #32]
    ldp     x2, x3, [sp, #16]
    ldp     x0, x1, [sp], #64
    RESTV
.endm

// LDCS sN|dN, sym : load a scalar constant (uses x14)
.macro LDCS r, s
    adrp    x14, \s@PAGE
    ldr     \r, [x14, \s@PAGEOFF]
.endm
// BCS vlo, vhi, sym : vbroadcastss ymm, [sym] -> both halves (uses x14)
.macro BCS lo, hi, s
    adrp    x14, \s@PAGE
    add     x14, x14, \s@PAGEOFF
    ld1r    {\lo\().4s}, [x14]
    mov     \hi\().16b, \lo\().16b
.endm
// FMA213 dlo, dhi, alo, ahi, clo, chi, tlo, thi :
//   vfmadd213ps d, a, c  (d = d*a + c, fused) through scratch t
.macro FMA213 dlo, dhi, alo, ahi, clo, chi, tlo, thi
    mov     \tlo\().16b, \clo\().16b
    fmla    \tlo\().4s, \dlo\().4s, \alo\().4s
    mov     \dlo\().16b, \tlo\().16b
    mov     \thi\().16b, \chi\().16b
    fmla    \thi\().4s, \dhi\().4s, \ahi\().4s
    mov     \dhi\().16b, \thi\().16b
.endm

    .text
    .p2align 2

    .globl sys_openat_ro
    .globl sys_openat_wr
    .globl sys_close
    .globl sys_fstat
    .globl sys_mmap_file
    .globl sys_mmap_anon
    .globl sys_munmap
    .globl sys_write_all
    .globl sys_clock_ns
    .globl sys_exit_group
    .globl sys_detect_cpus
    .globl str_len
    .globl str_eq
    .globl parse_u64
    .globl write_cstr
    .globl write_u64
    .globl write_f64_2dp

    .globl fast_expf_avx2
    .globl fast_expf_scalar
    .globl fast_sincos_f64
    .globl log_f64
    .globl exp_f64
    .globl init_rope_freqs
    .globl compute_rope_cs
    .globl softmax_avx2
    .globl argmax_f32
    .globl sample_top_p

// ============================================================================
// shared/syscalls.asm
// ============================================================================

// ----------------------------------------------------------------------------
// int64 sys_openat_ro(const char *path)
// x0 = path -> x9 = fd (or negative errno)
// Leaves x1 = path, x0 = AT_FDCWD, x2 = 0, x10 = 0 like the x86 original.
// ----------------------------------------------------------------------------
sys_openat_ro:
    mov     x1, x0
    mov     x0, #LNX_AT_FDCWD
    mov     w2, #0                      // O_RDONLY
    mov     w10, #0
    SYS_OPEN MAC_O_RDONLY
    RET

// ----------------------------------------------------------------------------
// int64 sys_openat_wr(const char *path)
// x0 = path -> x9 = fd (or negative errno)   (O_WRONLY|O_CREAT|O_TRUNC, 0644)
// ----------------------------------------------------------------------------
sys_openat_wr:
    mov     x1, x0
    mov     x0, #LNX_AT_FDCWD
    mov     w2, #LNX_O_WRONLY_CREAT_TR
    mov     w10, #LNX_MODE_0644
    SYS_OPEN MAC_O_WRONLY_CREAT_TR
    RET

// ----------------------------------------------------------------------------
// int64 sys_close(int fd)
// ----------------------------------------------------------------------------
sys_close:
    SYS     close
    RET

// ----------------------------------------------------------------------------
// int64 sys_fstat(int fd, void *statbuf)
// x0 = fd, x1 = statbuf (Linux layout, STAT_SIZE bytes) -> x9 = 0 or -errno
// DEVIATION: macOS fstat fills a private 144-byte struct stat; only st_size
// (macOS offset 96) is copied to [statbuf + STAT_ST_SIZE] (Linux offset 48).
// The rest of the caller's buffer is left untouched (nothing else is read by
// the trainer). On failure the caller's buffer is not written.
// ----------------------------------------------------------------------------
sys_fstat:
    PUSH    x1                          // caller's statbuf
    sub     sp, sp, #144                // macOS struct stat
    mov     x1, sp
    SYS     fstat
    ldr     x1, [sp, #144]              // restore statbuf (x86 keeps rsi)
    tbnz    x9, #63, Lsys_fstat_out
    ldr     x12, [sp, #MAC_STAT_ST_SIZE]
    str     x12, [x1, #STAT_ST_SIZE]
Lsys_fstat_out:
    add     sp, sp, #144
    POP     x1
    RET

// ----------------------------------------------------------------------------
// void *sys_mmap_file(uint64 size, int fd)
// x0 = size, x1 = fd -> x9 = mapped addr (or negative errno)
// ----------------------------------------------------------------------------
sys_mmap_file:
    mov     x4, x1                      // fd
    mov     x1, x0                      // length
    mov     w0, #0                      // addr = NULL
    mov     w2, #MAC_PROT_READ
    mov     w10, #LNX_MAP_PRIVATE
    mov     w3, #MAC_MAP_PRIVATE        // (x86 rcx is clobbered by syscall)
    mov     w5, #0                      // offset = 0
    SYS     mmap, 1
    RET

// ----------------------------------------------------------------------------
// void *sys_mmap_anon(uint64 size)
// x0 = size -> x9 = mapped addr (zeroed, page-aligned) or negative errno
// ----------------------------------------------------------------------------
sys_mmap_anon:
    mov     x1, x0                      // length
    mov     w0, #0                      // addr = NULL
    mov     w2, #MAC_PROT_RW
    mov     w10, #LNX_MAP_PRIV_ANON
    mov     w3, #MAC_MAP_PRIV_ANON
    mov     x4, #-1                     // fd = -1
    mov     w5, #0                      // offset = 0
    SYS     mmap, 1
    RET

// ----------------------------------------------------------------------------
// int64 sys_munmap(void *addr, uint64 size)
// ----------------------------------------------------------------------------
sys_munmap:
    SYS     munmap
    RET

// ----------------------------------------------------------------------------
// int64 sys_write_all(int fd, const void *buf, uint64 len)
// Handles partial writes reliably. Returns 0 on success, <0 on error.
// ----------------------------------------------------------------------------
sys_write_all:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    mov     w19, w0                     // fd
    mov     x21, x1                     // buf
    mov     x22, x2                     // remaining
Lsys_write_all_loop:
    cbz     x22, Lsys_write_all_done
    mov     w0, w19
    mov     x1, x21
    mov     x2, x22
    SYS     write, 1
    cmn     x9, #4                      // EINTR (4 on macOS too)
    b.eq    Lsys_write_all_loop
    cmp     x9, #0
    b.le    Lsys_write_all_err
    add     x21, x21, x9
    sub     x22, x22, x9
    b       Lsys_write_all_loop
Lsys_write_all_done:
    mov     w9, #0
    POP     x22
    POP     x21
    POP     x19
    RET
Lsys_write_all_err:
    POP     x22
    POP     x21
    POP     x19
    RET

// ----------------------------------------------------------------------------
// uint64 sys_clock_ns(void)
// Returns CLOCK_MONOTONIC time in nanoseconds (x9).
// Leaves x0 = macOS CLOCK_MONOTONIC (6, x86: 1), x1 = stale stack pointer.
// ----------------------------------------------------------------------------
sys_clock_ns:
    sub     sp, sp, #16                 // struct timespec { int64 tv_sec; int64 tv_nsec; }
    mov     w0, #MAC_CLOCK_MONOTONIC
    mov     x1, sp
    SYS     clock_gettime
    ldr     x9, [sp]                    // tv_sec
    MOVI    w12, 1000000000
    mul     x9, x9, x12
    ldr     x12, [sp, #8]
    add     x9, x9, x12                 // + tv_nsec
    add     sp, sp, #16
    RET

// ----------------------------------------------------------------------------
// void sys_exit_group(int code)   (C _exit; never returns)
// ----------------------------------------------------------------------------
sys_exit_group:
    bl      __exit
    brk     #0                          // hlt

// ----------------------------------------------------------------------------
// uint64 sys_detect_cpus(void)
// Returns >= 1 in x9 (falls back to 1 on error).
// DEVIATION: Linux sched_getaffinity + popcount of the mask is replaced by
// sysconf(_SC_NPROCESSORS_ONLN) (no affinity masks on macOS). The x86
// original clobbers rdi rsi rdx rcx r8 r9 r11; this one leaves x0 = 58 and
// preserves the others.
// ----------------------------------------------------------------------------
sys_detect_cpus:
    mov     w0, #MAC_SC_NPROCESSORS_ONLN
    SYS     sysconf, 1                  // long; -1 -> -errno (<= 0)
    cmp     x9, #0
    b.le    Lsys_detect_cpus_fallback
Lsys_detect_cpus_cnt_done:
    cbz     x9, Lsys_detect_cpus_fallback
    RET
Lsys_detect_cpus_fallback:
    mov     w9, #1
    RET

// ----------------------------------------------------------------------------
// uint64 str_len(const char *s)   x0 = s -> x9
// ----------------------------------------------------------------------------
str_len:
    mov     w9, #0
Lstr_len_lp:
    ldrb    w12, [x0, x9]
    cmp     w12, #0
    b.eq    Lstr_len_ret
    add     x9, x9, #1
    b       Lstr_len_lp
Lstr_len_ret:
    RET

// ----------------------------------------------------------------------------
// int str_eq(const char *a, const char *b) -> x9 = 1 if equal, 0 otherwise
// Clobbers x2, advances x0/x1 (like rdx/rdi/rsi in the original).
// ----------------------------------------------------------------------------
str_eq:
Lstr_eq_lp:
    ldrb    w9, [x0]
    ldrb    w2, [x1]
    cmp     w9, w2
    b.ne    Lstr_eq_ne
    cmp     w9, #0
    b.eq    Lstr_eq_eq
    add     x0, x0, #1
    add     x1, x1, #1
    b       Lstr_eq_lp
Lstr_eq_eq:
    mov     w9, #1
    RET
Lstr_eq_ne:
    mov     w9, #0
    RET

// ----------------------------------------------------------------------------
// uint64 parse_u64(const char *s)   x0 = s -> x9
// Parses unsigned decimal integer until non-digit. x0 ends on the first
// non-digit, x2 = (that byte - '0') as in the original.
// ----------------------------------------------------------------------------
parse_u64:
    mov     w9, #0
Lparse_u64_lp:
    ldrb    w2, [x0]
    sub     w2, w2, #'0'
    cmp     w2, #9
    b.hi    Lparse_u64_done
    mov     x12, #10
    mul     x9, x9, x12
    add     x9, x9, x2
    add     x0, x0, #1
    b       Lparse_u64_lp
Lparse_u64_done:
    RET

// ----------------------------------------------------------------------------
// void write_cstr(int fd, const char *s)   x0 = fd, x1 = s
// ----------------------------------------------------------------------------
write_cstr:
    PUSH    x19
    PUSH    x21
    mov     w19, w0
    mov     x21, x1
    mov     x0, x1
    CALL    str_len
    mov     w0, w19
    mov     x1, x21
    mov     x2, x9
    CALL    sys_write_all
    POP     x21
    POP     x19
    RET

// ----------------------------------------------------------------------------
// void write_u64(int fd, uint64 val)   x0 = fd, x1 = val
// ----------------------------------------------------------------------------
write_u64:
    PUSH    x19
    sub     sp, sp, #32
    mov     w19, w0                     // fd
    mov     x9, x1                      // val
    add     x3, sp, #31                 // write backwards
    mov     x4, x3                      // end ptr
    mov     w5, #10
    cbnz    x9, Lwrite_u64_lp
    sub     x3, x3, #1
    mov     w12, #'0'
    strb    w12, [x3]
    b       Lwrite_u64_emit
Lwrite_u64_lp:
    udiv    x12, x9, x5
    msub    x2, x12, x5, x9             // rdx = remainder
    mov     x9, x12                     // rax = quotient
    add     w2, w2, #'0'
    sub     x3, x3, #1
    strb    w2, [x3]
    cbnz    x9, Lwrite_u64_lp
Lwrite_u64_emit:
    mov     w0, w19
    mov     x1, x3
    sub     x2, x4, x3
    CALL    sys_write_all
    add     sp, sp, #32
    POP     x19
    RET

// ----------------------------------------------------------------------------
// void write_f64_2dp(int fd, double val)   x0 = fd, d0 = val
// Formats non-negative double with 2 decimal places (e.g., "123.45").
// ----------------------------------------------------------------------------
write_f64_2dp:
    PUSH    x19
    PUSH    x21
    sub     sp, sp, #16
    mov     w19, w0
    LDCS    d16, d_100                  // (v16 = upper ymm0, clobbered by VEX op)
    fmul    d0, d0, d16
    LDCS    d16, d_half_sc
    fadd    d0, d0, d16
    fcvtzs  x9, d0                      // scaled integer (val * 100)
    // DEVIATION fix-up: fcvtzs saturates a too-large positive value to
    // INT64_MAX where x86 cvttsd2si gives INT64_MIN (then clamped to 0 below).
    // INT64_MAX is never an exact conversion result, so map it to INT64_MIN.
    adds    x12, x9, #1
    csel    x9, x12, x9, vs
    cmp     x9, #0
    b.ge    Lwrite_f64_2dp_pos
    mov     w9, #0
Lwrite_f64_2dp_pos:
    mov     x3, #100
    udiv    x12, x9, x3
    msub    x2, x12, x3, x9             // rdx = frac (0..99)
    mov     x9, x12                     // rax = int part
    mov     x21, x2                     // save frac
    mov     w0, w19
    mov     x1, x9
    CALL    write_u64
    // Write ".XX"
    mov     w12, #'.'
    strb    w12, [sp]
    mov     x9, x21
    mov     x3, #10
    udiv    x12, x9, x3
    msub    x2, x12, x3, x9             // rdx = ones
    mov     x9, x12                     // rax = tens
    add     w9, w9, #'0'
    add     w2, w2, #'0'
    strb    w9, [sp, #1]
    strb    w2, [sp, #2]
    mov     w0, w19
    mov     x1, sp
    mov     w2, #3
    CALL    sys_write_all
    add     sp, sp, #16
    POP     x21
    POP     x19
    RET

// ============================================================================
// shared/math.asm (AVX2 + FMA path)
// ============================================================================

// ----------------------------------------------------------------------------
// ymm0 = fast_expf_avx2(ymm0)          (v0 lanes 0..3, v16 lanes 4..7)
// Clobbers ONLY ymm0..ymm5 = v0..v5, v16..v21 (and x14).
// Safe for all finite x: x < -87.33654 -> 0.0f, x > 88.37626 clamped.
// Cody-Waite range reduction + degree-6 Taylor polynomial (~2e-7 rel error).
// NaN inputs: ARM fmax/fmin propagate NaN where x86 maxps/minps would pick the
// constant (the result lane is still flushed to 0 by the GE mask).
// ----------------------------------------------------------------------------
fast_expf_avx2:
    BCS     v4, v20, f_exp_lo
    fcmge   v5.4s, v0.4s, v4.4s         // _CMP_GE_OS: mask = (x >= exp_lo)
    fcmge   v21.4s, v16.4s, v20.4s
    fmax    v0.4s, v0.4s, v4.4s
    fmax    v16.4s, v16.4s, v20.4s
    BCS     v4, v20, f_exp_hi
    fmin    v0.4s, v0.4s, v4.4s
    fmin    v16.4s, v16.4s, v20.4s

    BCS     v4, v20, f_log2e
    fmul    v1.4s, v0.4s, v4.4s
    fmul    v17.4s, v16.4s, v20.4s
    frintn  v1.4s, v1.4s                // k_f = round_nearest_even(x * log2e)
    frintn  v17.4s, v17.4s
    fcvtzs  v2.4s, v1.4s                // k_i = (int32)k_f (exact, integral)
    fcvtzs  v18.4s, v17.4s

    // Cody-Waite range reduction: r = (x - k_f*ln2_hi) - k_f*ln2_lo
    BCS     v4, v20, f_ln2_hi
    fmls    v0.4s, v1.4s, v4.4s
    fmls    v16.4s, v17.4s, v20.4s
    BCS     v4, v20, f_ln2_lo
    fmls    v0.4s, v1.4s, v4.4s
    fmls    v16.4s, v17.4s, v20.4s

    // Horner degree-6: 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*(c5 + r*c6)))))
    // (ymm1 = k_f is dead from here on: v1/v17 serve as the FMA213 scratch)
    BCS     v3, v19, f_exp_c6
    BCS     v4, v20, f_exp_c5
    FMA213  v3, v19, v0, v16, v4, v20, v1, v17
    BCS     v4, v20, f_exp_c4
    FMA213  v3, v19, v0, v16, v4, v20, v1, v17
    BCS     v4, v20, f_exp_c3
    FMA213  v3, v19, v0, v16, v4, v20, v1, v17
    BCS     v4, v20, f_exp_c2
    FMA213  v3, v19, v0, v16, v4, v20, v1, v17
    BCS     v4, v20, f_one
    FMA213  v3, v19, v0, v16, v4, v20, v1, v17
    FMA213  v3, v19, v0, v16, v4, v20, v1, v17

    // Reconstruct 2^k via IEEE-754 exponent shift: (k + 127) << 23
    BCS     v4, v20, i_127
    add     v2.4s, v2.4s, v4.4s
    add     v18.4s, v18.4s, v20.4s
    shl     v2.4s, v2.4s, #23
    shl     v18.4s, v18.4s, #23
    fmul    v0.4s, v3.4s, v2.4s
    fmul    v16.4s, v19.4s, v18.4s
    and     v0.16b, v0.16b, v5.16b      // flush underflowed lanes to 0.0
    and     v16.16b, v16.16b, v21.16b
    RET

// ----------------------------------------------------------------------------
// xmm0 = fast_expf_scalar(xmm0)        (s0 -> s0; clobbers as fast_expf_avx2)
// ----------------------------------------------------------------------------
fast_expf_scalar:
    dup     v0.4s, v0.s[0]              // vbroadcastss ymm0, xmm0
    mov     v16.16b, v0.16b
    CALL    fast_expf_avx2
    RET

// ----------------------------------------------------------------------------
// (d0=sin, d1=cos) = fast_sincos_f64(d0=angle_f64)
// Cody-Waite FP64 reduction by pi/2 + degree-11/10 Taylor polynomial.
// Clobbers x9 (rax), x14, v0..v5.
// ----------------------------------------------------------------------------
fast_sincos_f64:
    LDCS    d1, d_inv_pio2
    fmul    d1, d0, d1
    frintn  d1, d1                      // q_d = round(x * 2/pi)
    fcvtns  x9, d1                      // q = (int64)q_d

    // r = (x - q_d * pio2_hi) - q_d * pio2_lo
    LDCS    d2, d_pio2_hi
    fmsub   d0, d1, d2, d0
    LDCS    d2, d_pio2_lo
    fmsub   d0, d1, d2, d0              // d0 = r in [-pi/4, +pi/4]

    fmul    d2, d0, d0                  // d2 = r^2

    // sin(r) = r * (1 + r2*(s1 + r2*(s2 + r2*(s3 + r2*(s4 + r2*s5)))))
    // (memory operands are loaded through d5, which the original clobbers)
    LDCS    d3, d_sin_s5
    LDCS    d5, d_sin_s4
    fmadd   d3, d3, d2, d5
    LDCS    d5, d_sin_s3
    fmadd   d3, d3, d2, d5
    LDCS    d5, d_sin_s2
    fmadd   d3, d3, d2, d5
    LDCS    d5, d_sin_s1
    fmadd   d3, d3, d2, d5
    LDCS    d5, d_one
    fmadd   d3, d3, d2, d5
    fmul    d3, d3, d0                  // d3 = sin(r)

    // cos(r) = 1 + r2*(c1 + r2*(c2 + r2*(c3 + r2*(c4 + r2*c5))))
    LDCS    d4, d_cos_c5
    LDCS    d5, d_cos_c4
    fmadd   d4, d4, d2, d5
    LDCS    d5, d_cos_c3
    fmadd   d4, d4, d2, d5
    LDCS    d5, d_cos_c2
    fmadd   d4, d4, d2, d5
    LDCS    d5, d_cos_c1
    fmadd   d4, d4, d2, d5
    LDCS    d5, d_one
    fmadd   d4, d4, d2, d5              // d4 = cos(r)

    // Quadrant selection based on q & 3
    and     w9, w9, #3
    cbz     w9, Lfast_sincos_f64_q0
    cmp     w9, #1
    b.eq    Lfast_sincos_f64_q1
    cmp     w9, #2
    b.eq    Lfast_sincos_f64_q2
    // q == 3: sin = -cos_r, cos = sin_r
    fneg    d0, d4
    fmov    d1, d3
    RET
Lfast_sincos_f64_q0:
    // q == 0: sin = sin_r, cos = cos_r
    fmov    d0, d3
    fmov    d1, d4
    RET
Lfast_sincos_f64_q1:
    // q == 1: sin = cos_r, cos = -sin_r
    fmov    d0, d4
    fneg    d1, d3
    RET
Lfast_sincos_f64_q2:
    // q == 2: sin = -sin_r, cos = -cos_r
    fneg    d0, d3
    fneg    d1, d4
    RET

// ----------------------------------------------------------------------------
// d0 = log_f64(d0 = x > 0)
// Exact range reduction x = m * 2^e with m in [sqrt(2)/2, sqrt(2)],
// then ln(m) = 2*u*(1 + u^2/3 + u^4/5 + ... + u^12/13), u = (m-1)/(m+1).
// Clobbers x9 (rax), x3 (rcx), x2 (rdx), x14, v0..v4.
// ----------------------------------------------------------------------------
log_f64:
    fmov    x9, d0
    mov     x3, x9
    lsr     x3, x3, #52
    and     w3, w3, #0x7FF
    sub     x3, x3, #1023               // x3 = exponent e

    // Replace exponent with 1023 -> m in [1.0, 2.0)
    MOVQ    x2, 0x000FFFFFFFFFFFFF
    and     x9, x9, x2
    MOVQ    x2, 0x3FF0000000000000
    orr     x9, x9, x2
    fmov    d0, x9                      // m

    // If m >= sqrt(2), m *= 0.5, e += 1
    LDCS    d1, d_sqrt2
    fcmp    d0, d1
    b.lt    Llog_f64_reduced            // jb (below or unordered)
    LDCS    d1, d_half
    fmul    d0, d0, d1
    add     x3, x3, #1
Llog_f64_reduced:
    // u = (m - 1) / (m + 1)
    LDCS    d1, d_one
    fsub    d2, d0, d1
    fadd    d3, d0, d1
    fdiv    d0, d2, d3                  // u
    fmul    d2, d0, d0                  // u^2

    // Horner: 1 + u^2*(1/3 + u^2*(1/5 + u^2*(1/7 + u^2*(1/9 + u^2*(1/11 + u^2/13)))))
    // (memory operands through d4, overwritten below by the original too)
    LDCS    d3, d_inv13
    LDCS    d4, d_inv11
    fmadd   d3, d3, d2, d4
    LDCS    d4, d_inv9
    fmadd   d3, d3, d2, d4
    LDCS    d4, d_inv7
    fmadd   d3, d3, d2, d4
    LDCS    d4, d_inv5
    fmadd   d3, d3, d2, d4
    LDCS    d4, d_inv3
    fmadd   d3, d3, d2, d4
    LDCS    d4, d_one
    fmadd   d3, d3, d2, d4
    fmul    d3, d3, d0
    fadd    d3, d3, d3                  // 2 * u * poly = ln(m)

    scvtf   d4, x3                      // (double)e
    LDCS    d1, d_ln2_full
    fmadd   d3, d4, d1, d3              // ln(m) + e*ln2 (fused)
    fmov    d0, d3
    RET

// ----------------------------------------------------------------------------
// d0 = exp_f64(d0 = x)
// Range reduction + degree-10 Taylor polynomial in FP64 (~1e-13 rel err).
// Clobbers x9 (rax), x14, v0..v3.
// ----------------------------------------------------------------------------
exp_f64:
    LDCS    d1, d_log2e
    fmul    d1, d0, d1
    frintn  d1, d1                      // k_d
    fcvtns  x9, d1                      // k

    LDCS    d2, d_ln2_hi
    fmsub   d0, d1, d2, d0
    LDCS    d2, d_ln2_lo
    fmsub   d0, d1, d2, d0              // r in [-ln2/2, ln2/2]

    // Degree-10 Horner (memory operands through d2, overwritten below)
    LDCS    d3, d_e10
    LDCS    d2, d_e9
    fmadd   d3, d3, d0, d2
    LDCS    d2, d_e8
    fmadd   d3, d3, d0, d2
    LDCS    d2, d_e7
    fmadd   d3, d3, d0, d2
    LDCS    d2, d_e6
    fmadd   d3, d3, d0, d2
    LDCS    d2, d_e5
    fmadd   d3, d3, d0, d2
    LDCS    d2, d_e4
    fmadd   d3, d3, d0, d2
    LDCS    d2, d_e3
    fmadd   d3, d3, d0, d2
    LDCS    d2, d_half
    fmadd   d3, d3, d0, d2
    LDCS    d2, d_one
    fmadd   d3, d3, d0, d2
    fmadd   d3, d3, d0, d2

    add     x9, x9, #1023
    lsl     x9, x9, #52
    fmov    d2, x9                      // 2^k
    fmul    d0, d3, d2
    RET

// ----------------------------------------------------------------------------
// void init_rope_freqs(double *out, uint64 head_dim, float rope_theta)
// x0 = out (head_dim/2 doubles), x1 = head_dim, s0 = rope_theta
// inv_freq[i] = exp_f64( -ln(rope_theta) * (2*i) / head_dim )
// ----------------------------------------------------------------------------
init_rope_freqs:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    sub     sp, sp, #16                 // save ln_theta / head_dim on stack

    mov     x21, x0                     // out
    mov     x22, x1                     // head_dim
    fcvt    d0, s0
    CALL    log_f64                     // d0 = ln(rope_theta)
    scvtf   d1, x22                     // (double)head_dim
    fdiv    d0, d0, d1                  // ln(theta) / head_dim
    fneg    d0, d0                      // -ln(theta) / head_dim
    str     d0, [sp]                    // step = -ln(theta) / head_dim

    lsr     x22, x22, #1                // half_dim = head_dim / 2
    mov     w19, #0                     // i = 0
Linit_rope_freqs_lp:
    cmp     x19, x22
    b.hs    Linit_rope_freqs_done
    add     x9, x19, x19                // 2 * i
    scvtf   d0, x9
    ldr     d1, [sp]                    // (memory operand; xmm1 is clobbered)
    fmul    d0, d0, d1                  // -ln(theta) * (2*i) / head_dim
    CALL    exp_f64
    str     d0, [x21, x19, lsl #3]
    add     x19, x19, #1
    b       Linit_rope_freqs_lp
Linit_rope_freqs_done:
    add     sp, sp, #16
    POP     x22
    POP     x21
    POP     x19
    RET

// ----------------------------------------------------------------------------
// void compute_rope_cs(float *cos_out, float *sin_out, const double *inv_freq,
//                      uint64 half_dim, uint64 pos)
// x0 = cos_out, x1 = sin_out, x2 = inv_freq, x3 = half_dim, x4 = pos
// ----------------------------------------------------------------------------
compute_rope_cs:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #16

    mov     x21, x0                     // cos_out
    mov     x22, x1                     // sin_out
    mov     x23, x2                     // inv_freq
    mov     x24, x3                     // half_dim
    scvtf   d0, x4
    str     d0, [sp]                    // (double)pos

    mov     w19, #0
Lcompute_rope_cs_lp:
    cmp     x19, x24
    b.hs    Lcompute_rope_cs_done
    ldr     d0, [sp]
    ldr     d1, [x23, x19, lsl #3]      // (memory operand; xmm1 is clobbered)
    fmul    d0, d0, d1                  // angle = pos * inv_freq[i]
    CALL    fast_sincos_f64             // d0 = sin, d1 = cos
    fcvt    s0, d0
    fcvt    s1, d1
    str     s0, [x22, x19, lsl #2]      // sin_out[i]
    str     s1, [x21, x19, lsl #2]      // cos_out[i]
    add     x19, x19, #1
    b       Lcompute_rope_cs_lp
Lcompute_rope_cs_done:
    add     sp, sp, #16
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x19
    RET

// ----------------------------------------------------------------------------
// void softmax_avx2(float *x, uint64 n)
// x0 = x, x1 = n (arbitrary n >= 1)
// Clobbers x9 (rax), x3 (rcx), x12, x14, ymm0..ymm8 (v0..v8, v16..v24).
// NaN: fmax propagates NaN where x86 maxss would keep the memory operand.
// ----------------------------------------------------------------------------
softmax_avx2:
    PUSH    x19
    PUSH    x21
    mov     x21, x0                     // x
    mov     x19, x1                     // n

    // Pass 1: find max_val in s6
    ldr     s6, [x21]
    mov     x3, #1
Lsoftmax_avx2_max_lp:
    cmp     x3, x19
    b.hs    Lsoftmax_avx2_max_done
    ldr     s22, [x21, x3, lsl #2]      // (v22 = upper ymm6, rewritten below)
    fmax    s6, s6, s22
    add     x3, x3, #1
    b       Lsoftmax_avx2_max_lp
Lsoftmax_avx2_max_done:
    dup     v6.4s, v6.s[0]              // ymm6 = max_val (preserved across fast_expf_avx2)
    mov     v22.16b, v6.16b
    movi    v7.2d, #0                   // ymm7 = sum accumulator (preserved!)
    movi    v23.2d, #0
    mov     x3, #0                      // index i

    // Pass 2a: 8-wide exp(x - max)
Lsoftmax_avx2_exp8_lp:
    add     x9, x3, #8
    cmp     x9, x19
    b.hi    Lsoftmax_avx2_exp1_lp
    add     x12, x21, x3, lsl #2
    ldp     q0, q16, [x12]
    fsub    v0.4s, v0.4s, v6.4s
    fsub    v16.4s, v16.4s, v22.4s
    CALL    fast_expf_avx2              // clobbers ymm0..ymm5 only!
    add     x12, x21, x3, lsl #2
    stp     q0, q16, [x12]
    fadd    v7.4s, v7.4s, v0.4s
    fadd    v23.4s, v23.4s, v16.4s
    add     x3, x3, #8
    b       Lsoftmax_avx2_exp8_lp

    // Horizontal sum of ymm7 -> xmm7
Lsoftmax_avx2_exp1_lp:
    mov     v8.16b, v23.16b             // vextractf128 xmm8, ymm7, 1
    fadd    v7.4s, v7.4s, v8.4s
    faddp   v7.4s, v7.4s, v7.4s         // vhaddps xmm7, xmm7, xmm7
    faddp   v7.4s, v7.4s, v7.4s

    // Pass 2b: scalar tail
Lsoftmax_avx2_tail_lp:
    cmp     x3, x19
    b.hs    Lsoftmax_avx2_norm
    ldr     s0, [x21, x3, lsl #2]
    fsub    s0, s0, s6
    CALL    fast_expf_scalar
    str     s0, [x21, x3, lsl #2]
    fadd    s7, s7, s0
    add     x3, x3, #1
    b       Lsoftmax_avx2_tail_lp

    // Pass 3: divide by sum
Lsoftmax_avx2_norm:
    LDCS    s0, f_one
    fdiv    s7, s0, s7                  // inv_sum
    dup     v7.4s, v7.s[0]
    mov     v23.16b, v7.16b
    mov     x3, #0
Lsoftmax_avx2_norm8_lp:
    add     x9, x3, #8
    cmp     x9, x19
    b.hi    Lsoftmax_avx2_norm1_lp
    add     x12, x21, x3, lsl #2
    ldp     q0, q16, [x12]
    fmul    v0.4s, v0.4s, v7.4s
    fmul    v16.4s, v16.4s, v23.4s
    stp     q0, q16, [x12]
    add     x3, x3, #8
    b       Lsoftmax_avx2_norm8_lp
Lsoftmax_avx2_norm1_lp:
    cmp     x3, x19
    b.hs    Lsoftmax_avx2_done
    ldr     s0, [x21, x3, lsl #2]
    fmul    s0, s0, s7
    str     s0, [x21, x3, lsl #2]
    add     x3, x3, #1
    b       Lsoftmax_avx2_norm1_lp
Lsoftmax_avx2_done:
    POP     x21
    POP     x19
    RET

// ----------------------------------------------------------------------------
// uint64 argmax_f32(const float *x, uint64 n)
// x0 = x, x1 = n -> x9 = index of maximum float (first index on tie)
// Clobbers x2 (rdx), x3 (rcx), x4 (r8), x5 (r9), x12, x14, ymm0..ymm5.
// ----------------------------------------------------------------------------
argmax_f32:
    cmp     x1, #8
    b.lo    Largmax_f32_scalar_init

    sub     sp, sp, #64                 // 32B vals + 32B idxs
    ldp     q0, q16, [x0]               // best_vals = x[0..7]
    adrp    x14, i_iota8@PAGE
    add     x14, x14, i_iota8@PAGEOFF
    ldp     q1, q17, [x14]              // best_idxs = [0..7]
    BCS     v3, v19, i_eight            // step = [8..8]
    add     v2.4s, v1.4s, v3.4s         // cur_idxs = [8..15]
    add     v18.4s, v17.4s, v19.4s
    mov     x3, #8
    mov     x2, x1
    and     x2, x2, #-8                 // n8 = n & ~7
Largmax_f32_v_lp:
    cmp     x3, x2
    b.hs    Largmax_f32_v_red
    add     x12, x0, x3, lsl #2
    ldp     q4, q20, [x12]
    fcmgt   v5.4s, v4.4s, v0.4s         // _CMP_GT_OS: strict > preserves first index
    fcmgt   v21.4s, v20.4s, v16.4s
    bit     v0.16b, v4.16b, v5.16b      // vblendvps ymm0, ymm0, ymm4, ymm5
    bit     v16.16b, v20.16b, v21.16b
    bit     v1.16b, v2.16b, v5.16b      // vblendvps ymm1, ymm1, ymm2, ymm5
    bit     v17.16b, v18.16b, v21.16b
    add     v2.4s, v2.4s, v3.4s
    add     v18.4s, v18.4s, v19.4s
    add     x3, x3, #8
    b       Largmax_f32_v_lp

Largmax_f32_v_red:
    stp     q0, q16, [sp]
    stp     q1, q17, [sp, #32]
    ldr     s0, [sp]                    // best_val
    ldr     w9, [sp, #32]               // best_idx (zero-extended)
    mov     w4, #1
Largmax_f32_red8:
    cmp     w4, #8
    b.hs    Largmax_f32_v_tail
    ldr     s1, [sp, x4, lsl #2]
    add     x12, sp, #32
    ldr     w5, [x12, x4, lsl #2]
    fcmp    s1, s0
    b.gt    Largmax_f32_take8           // ja
    b.lt    Largmax_f32_next8           // jb
    // Tie: keep smaller index
    cmp     x5, x9
    b.hs    Largmax_f32_next8
Largmax_f32_take8:
    fmov    s0, s1
    mov     x9, x5
Largmax_f32_next8:
    add     w4, w4, #1
    b       Largmax_f32_red8

Largmax_f32_v_tail:
    add     sp, sp, #64
    b       Largmax_f32_tail_lp

Largmax_f32_scalar_init:
    mov     w9, #0                      // best_idx = 0
    ldr     s0, [x0]                    // best_val = x[0]
    mov     x3, #1
Largmax_f32_tail_lp:
    cmp     x3, x1
    b.hs    Largmax_f32_done
    ldr     s1, [x0, x3, lsl #2]
    fcmp    s1, s0
    b.le    Largmax_f32_next            // jbe
    fmov    s0, s1
    mov     x9, x3
Largmax_f32_next:
    add     x3, x3, #1
    b       Largmax_f32_tail_lp
Largmax_f32_done:
    RET

// ----------------------------------------------------------------------------
// uint64 sample_top_p(float *logits, float *probs, uint64 vocab,
//                     float temp, float topp, uint64 *rng_state)
// x0 = logits, x1 = probs, x2 = vocab, s0 = temp, s1 = topp, x3 = &rng
// -> x9 = sampled token ID.
// ----------------------------------------------------------------------------
sample_top_p:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    PUSH    x23
    sub     sp, sp, #16

    mov     x21, x0                     // logits
    mov     x22, x1                     // probs
    mov     x23, x2                     // vocab
    mov     x19, x3                     // &rng_state
    str     s1, [sp]                    // save topp

    // Scale logits[i] / temp -> probs[i]
    LDCS    s2, f_one
    fdiv    s2, s2, s0                  // inv_temp
    dup     v2.4s, v2.s[0]
    mov     v18.16b, v2.16b
    mov     w9, #0
Lsample_top_p_sc_lp:
    add     x3, x9, #8
    cmp     x3, x23
    b.hi    Lsample_top_p_sc_tail
    add     x12, x21, x9, lsl #2
    ldp     q3, q19, [x12]
    fmul    v3.4s, v3.4s, v2.4s
    fmul    v19.4s, v19.4s, v18.4s
    add     x12, x22, x9, lsl #2
    stp     q3, q19, [x12]
    add     x9, x9, #8
    b       Lsample_top_p_sc_lp
Lsample_top_p_sc_tail:
    cmp     x9, x23
    b.hs    Lsample_top_p_do_sm
    ldr     s3, [x21, x9, lsl #2]
    fmul    s3, s3, s2
    str     s3, [x22, x9, lsl #2]
    add     x9, x9, #1
    b       Lsample_top_p_sc_tail

Lsample_top_p_do_sm:
    mov     x0, x22
    mov     x1, x23
    CALL    softmax_avx2

    // xorshift64* -> uniform u in [0, 1)
    ldr     x9, [x19]
    eor     x9, x9, x9, lsr #12
    eor     x9, x9, x9, lsl #25
    eor     x9, x9, x9, lsr #27
    str     x9, [x19]
    MOVQ    x2, 0x2545F4914F6CDD1D
    mul     x9, x9, x2
    lsr     x9, x9, #40                 // top 24 bits -> [0, 2^24)
    scvtf   s0, w9
    LDCS    s1, f_inv_2p24              // (xmm1 clobbered by softmax already)
    fmul    s0, s0, s1                  // u in [0, 1)

    // Top-p cutoff filter (see shared/math.asm)
    ldr     s4, [sp]                    // topp
    LDCS    s5, f_one
    fsub    s5, s5, s4                  // 1 - topp
    LDCS    s1, f_tiny
    fcmp    s5, s1
    b.le    Lsample_top_p_full_cdf      // jbe

    // Find max prob -> threshold
    ldr     s3, [x22]
    mov     x3, #1
Lsample_top_p_mp_lp:
    cmp     x3, x23
    b.hs    Lsample_top_p_mp_done
    ldr     s1, [x22, x3, lsl #2]
    fmax    s3, s3, s1
    add     x3, x3, #1
    b       Lsample_top_p_mp_lp
Lsample_top_p_mp_done:
    LDCS    s1, f_min_p
    fmul    s3, s3, s1                  // min_p = max_p * (1 - topp)
    fmul    s3, s3, s5
    // Sum kept probs
    movi    v6.2d, #0
    mov     x3, #0
Lsample_top_p_sum_lp:
    cmp     x3, x23
    b.hs    Lsample_top_p_sum_done
    ldr     s7, [x22, x3, lsl #2]
    fcmp    s7, s3
    b.lt    Lsample_top_p_sum_skip      // jb
    fadd    s6, s6, s7
Lsample_top_p_sum_skip:
    add     x3, x3, #1
    b       Lsample_top_p_sum_lp
Lsample_top_p_sum_done:
    fmul    s0, s0, s6                  // target = u * kept_sum
    movi    v6.2d, #0
    mov     w9, #0
    mov     w2, #0                      // last valid index
Lsample_top_p_cdf_filt:
    cmp     x9, x23
    b.hs    Lsample_top_p_ret_last
    ldr     s7, [x22, x9, lsl #2]
    fcmp    s7, s3
    b.lt    Lsample_top_p_cf_next       // jb
    mov     x2, x9
    fadd    s6, s6, s7
    fcmp    s6, s0
    b.ge    Lsample_top_p_ret_rax       // jae
Lsample_top_p_cf_next:
    add     x9, x9, #1
    b       Lsample_top_p_cdf_filt
Lsample_top_p_ret_last:
    mov     x9, x2
    b       Lsample_top_p_ret_rax

Lsample_top_p_full_cdf:
    movi    v6.2d, #0
    mov     w9, #0
Lsample_top_p_cdf_lp:
    cmp     x9, x23
    b.hs    Lsample_top_p_ret_end
    ldr     s7, [x22, x9, lsl #2]       // (memory operand; xmm7 clobbered by softmax)
    fadd    s6, s6, s7
    fcmp    s6, s0
    b.ge    Lsample_top_p_ret_rax       // jae
    add     x9, x9, #1
    b       Lsample_top_p_cdf_lp
Lsample_top_p_ret_end:
    sub     x9, x23, #1
Lsample_top_p_ret_rax:
    add     sp, sp, #16
    POP     x23
    POP     x22
    POP     x21
    POP     x19
    RET

// ============================================================================
// Constants
// ============================================================================
    .section __TEXT,__const
    .p2align 5
i_iota8:     .long 0, 1, 2, 3, 4, 5, 6, 7
i_eight:     .long 8
i_127:       .long 127
f_one:       .float 1.0
f_exp_hi:    .float 88.3762626647949
f_exp_lo:    .float -87.3365447504000
f_log2e:     .float 1.4426950408889634
f_ln2_hi:    .float 0.693359375
f_ln2_lo:    .float -0.000212194440
f_exp_c2:    .float 0.5
f_exp_c3:    .float 0.1666666716337204
f_exp_c4:    .float 0.0416666679084301
f_exp_c5:    .float 0.008333333767950535
f_exp_c6:    .float 0.0013888889225199819
f_inv_2p24:  .float 5.960464477539063e-8
f_tiny:      .float 1.0e-5
f_min_p:     .float 1.0

    .p2align 3
// from shared/syscalls.asm (d_half renamed d_half_sc: math.asm has one too)
d_100:       .double 100.0
d_half_sc:   .double 0.5
// from shared/math.asm
d_one:       .double 1.0
d_half:      .double 0.5
d_sqrt2:     .double 1.4142135623730951
d_ln2_full:  .double 0.69314718055994530942
d_log2e:     .double 1.44269504088896340736
d_ln2_hi:    .double 0.69314718055994530942
d_ln2_lo:    .double 0.0
d_inv_pio2:  .double 0.63661977236758134308
d_pio2_hi:   .quad 0x3FF921FB54400000       // exact high 33 bits of pi/2
d_pio2_lo:   .quad 0x3DD0B4611A626331       // pi/2 - pio2_hi
d_sin_s1:    .double -0.16666666666666666667
d_sin_s2:    .double  0.00833333333333333333
d_sin_s3:    .double -0.00019841269841269841
d_sin_s4:    .double  0.00000275573192239859
d_sin_s5:    .double -0.00000002505210838544
d_cos_c1:    .double -0.5
d_cos_c2:    .double  0.04166666666666666667
d_cos_c3:    .double -0.00138888888888888889
d_cos_c4:    .double  0.00002480158730158730
d_cos_c5:    .double -0.00000027557319223986
d_inv3:      .double 0.33333333333333333333
d_inv5:      .double 0.2
d_inv7:      .double 0.14285714285714285714
d_inv9:      .double 0.11111111111111111111
d_inv11:     .double 0.09090909090909090909
d_inv13:     .double 0.07692307692307692308
d_e3:        .double 0.16666666666666666667
d_e4:        .double 0.04166666666666666667
d_e5:        .double 0.00833333333333333333
d_e6:        .double 0.00138888888888888889
d_e7:        .double 0.00019841269841269841
d_e8:        .double 0.00002480158730158730
d_e9:        .double 0.00000275573192239859
d_e10:       .double 0.00000027557319223986
