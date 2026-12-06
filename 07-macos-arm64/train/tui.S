// ============================================================================
// tui.S — AArch64 / Mach-O port of 03-minigpt-train/tui.asm
// Flicker-free live ANSI/UTF-8 TUI dashboard (80x24 frame, 70x9 Braille loss
// curve, progress bar, metrics, live sample box). Label-by-label translation;
// see train.h for the register map and the CALL/RET/SYS conventions.
// ============================================================================
#include "train.h"

#define PLOT_COLS           70
#define PLOT_ROWS           9
#define PLOT_PX_W           140         // 70 * 2
#define PLOT_PX_H           36          // 9 * 4
#define MAX_TRAIN_HIST      16384
#define MAX_VAL_HIST        1024
#define MAX_SAMPLE_CAP      1024

// ---- local helper macros (unique TUI_ prefix) ----
// d = [s] for a double constant in __TEXT,__const (uses x12)
.macro TUI_LDD d, s
    adrp    x12, \s@PAGE
    ldr     \d, [x12, \s@PAGEOFF]
.endm
// x86 cvttsd2si r64, xmm: NaN / out of range -> 0x8000000000000000 (the
// "integer indefinite"), whereas fcvtzs saturates (NaN -> 0). Uses x16, x17.
.macro TUI_CVTTSD2SI xd, dn
    fcvtzs  \xd, \dn
    movz    x16, #0x8000, lsl #48
    sub     x17, x16, #1
    cmp     \xd, x17
    csel    \xd, x16, \xd, eq
    fcmp    \dn, \dn
    csel    \xd, x16, \xd, vs
.endm
// lea rsi, [rel s] ; call tb_ansi
.macro TUI_A s
    ADRG    x1, \s
    CALL    tb_ansi
.endm
// lea rsi, [rel s] ; call tb_ascii
.macro TUI_S s
    ADRG    x1, \s
    CALL    tb_ascii
.endm
// lea rsi, [rel s] ; mov edx, w ; call tb_utf8
.macro TUI_U s, w
    ADRG    x1, \s
    mov     w2, #\w
    CALL    tb_utf8
.endm
// mov byte [r12], c ; inc r12 ; inc r13
.macro TUI_CH c
    mov     w12, #\c
    strb    w12, [x21], #1
    add     x22, x22, #1
.endm

    .text
    .p2align 2

    .globl  g_sample_capture
    .globl  tui_isatty_stdout
    .globl  tui_init
    .globl  tui_record_train
    .globl  tui_record_val
    .globl  tui_sample_begin
    .globl  tui_sample_push_byte
    .globl  tui_sample_end
    .globl  tui_render
    .globl  tui_finish

// ============================================================================
// uint64 tui_isatty_stdout(void) -> rax(x9) (1 if stdout is TTY, 0 otherwise)
// DEVIATION: the x86 used raw Linux ioctl(1, TCGETS, &termios); on macOS we
// call libSystem isatty(1) (returns 1/0, never -1) via SYS. Same contract:
// x9 = 1 for a TTY, else 0; rcx(x3) = the same value as in the original.
// ============================================================================
tui_isatty_stdout:
    mov     w0, #1                      // stdout
    SYS     isatty
    mov     w3, #0
    cmp     x9, #0
    cset    w3, ne                      // isatty != 0 <=> ioctl == 0
    mov     w9, w3
    RET

// ============================================================================
// void tui_init(uint64 threads)
// Clears history & sample buffer, hides cursor and clears screen once.
// ============================================================================
tui_init:
    STG     x0, tui_threads
    STG     xzr, tui_n_train
    STG     xzr, tui_cur_step1
    STG     xzr, tui_val_cnt
    STG     xzr, tui_has_val
    STG     xzr, tui_sample_len
    STG     xzr, tui_sample_step
    STG     xzr, tui_step_ns
    STG     xzr, tui_elapsed_ns
    STG     xzr, g_sample_capture

    MOVI    w9, 0x4479C000              // 999.0f
    STG     w9, tui_best_val
    STG     wzr, tui_last_loss
    STG     wzr, tui_last_val
    STG     wzr, tui_last_gnorm
    STG     wzr, tui_last_lr

    // Emit "\x1b[?25l\x1b[2J\x1b[H" (hide cursor, clear screen once, cursor home)
    mov     w0, #1
    ADRG    x1, Lansi_enter
    mov     w2, #(Lansi_enter_end - Lansi_enter)
    b       sys_write_all

// ============================================================================
// void tui_record_train(uint64 step0, float loss, float gnorm, float lr,
//                       uint64 step_ns, uint64 elapsed_ns)
// x0=step0, s0=loss, s1=gnorm, s2=lr, x1=step_ns, x2=elapsed_ns
// ============================================================================
tui_record_train:
    STG     s0, tui_last_loss
    STG     s1, tui_last_gnorm
    STG     s2, tui_last_lr
    STG     x1, tui_step_ns
    STG     x2, tui_elapsed_ns
    add     x9, x0, #1
    STG     x9, tui_cur_step1
    cmp     x0, #(MAX_TRAIN_HIST >> 12), lsl #12
    b.hs    Ltui_record_train_ret
    ADRG    x3, tui_train_hist
    str     s0, [x3, x0, lsl #2]
    LDG     x12, tui_n_train
    cmp     x9, x12
    b.ls    Ltui_record_train_ret
    STG     x9, tui_n_train
Ltui_record_train_ret:
    RET

// ============================================================================
// void tui_record_val(uint64 step_num, float val_loss)
// x0=step_num, s0=val_loss
// ============================================================================
tui_record_val:
    STG     s0, tui_last_val
    mov     x12, #1
    STG     x12, tui_has_val
    LDG     s1, tui_best_val
    fcmp    s0, s1
    b.ge    Ltui_record_val_append      // jae (unordered -> not taken)
    STG     s0, tui_best_val
Ltui_record_val_append:
    LDG     x9, tui_val_cnt
    cmp     x9, #MAX_VAL_HIST
    b.hs    Ltui_record_val_ret
    ADRG    x3, tui_val_step
    str     x0, [x3, x9, lsl #3]
    ADRG    x3, tui_val_hist
    str     s0, [x3, x9, lsl #2]
    add     x9, x9, #1
    STG     x9, tui_val_cnt
Ltui_record_val_ret:
    RET

// ============================================================================
// Sample capture hooks called around gpt_sample in TUI mode
// ============================================================================
tui_sample_begin:
    STG     x0, tui_sample_step
    STG     xzr, tui_sample_len
    mov     x12, #1
    STG     x12, g_sample_capture
    RET

// void tui_sample_push_byte(uint32 ch)   (w0 = ch)
tui_sample_push_byte:
    LDG     x9, tui_sample_len
    cmp     x9, #(MAX_SAMPLE_CAP - 1)
    b.hs    Ltui_sample_push_byte_ret
    ADRG    x3, tui_sample_buf
    strb    w0, [x3, x9]
    add     x9, x9, #1
    STG     x9, tui_sample_len
Ltui_sample_push_byte_ret:
    RET

tui_sample_end:
    STG     xzr, g_sample_capture
    LDG     x9, tui_sample_len
    ADRG    x3, tui_sample_buf
    strb    wzr, [x3, x9]
    RET

// ============================================================================
// void tui_finish(void)
// Renders final frame, moves cursor to row 25 col 1 & shows cursor cleanly.
// ============================================================================
tui_finish:
    CALL    tui_render
    mov     w0, #1
    ADRG    x1, Lansi_leave
    mov     w2, #(Lansi_leave_end - Lansi_leave)
    b       sys_write_all

// ============================================================================
// BUFFER BUILDER HELPERS
// Convention inside tui_render:
//   r12 (x21) = current write ptr in tui_out_buf
//   r13 (x22) = current visible column on row (0..80)
//   All helpers preserve rbx, rbp, r14, r15 (x19, x20, x23, x24).
// ============================================================================

// tb_ansi(rsi = cstr): copy raw bytes, do NOT change r13
tb_ansi:
Ltb_ansi_lp:
    ldrb    w12, [x1]
    bfi     x9, x12, #0, #8             // mov al, [rsi] (upper rax kept)
    cbz     w12, Ltb_ansi_done
    strb    w12, [x21], #1
    add     x1, x1, #1
    b       Ltb_ansi_lp
Ltb_ansi_done:
    RET

// tb_ascii(rsi = cstr): copy pure ASCII bytes, increment r13 per byte
tb_ascii:
Ltb_ascii_lp:
    ldrb    w12, [x1]
    bfi     x9, x12, #0, #8             // mov al, [rsi]
    cbz     w12, Ltb_ascii_done
    strb    w12, [x21], #1
    add     x22, x22, #1
    add     x1, x1, #1
    b       Ltb_ascii_lp
Ltb_ascii_done:
    RET

// tb_utf8(rsi = cstr, rdx = visible_width)
tb_utf8:
    add     x22, x22, x2
    b       tb_ansi

// tb_repeat_utf8(rsi = single-col utf8 cstr, rcx = count)
tb_repeat_utf8:
    PUSH    x19
    mov     x19, x1
Ltb_repeat_utf8_lp:
    cbz     x3, Ltb_repeat_utf8_done
    mov     x1, x19
    CALL    tb_ansi
    add     x22, x22, #1
    sub     x3, x3, #1
    b       Ltb_repeat_utf8_lp
Ltb_repeat_utf8_done:
    POP     x19
    RET

// tb_u64(rdi = val)
tb_u64:
    sub     sp, sp, #32
    mov     x9, x0
    add     x3, sp, #31
    mov     x4, x3
    mov     w5, #10
    cbnz    x9, Ltb_u64_lp
    sub     x3, x3, #1
    mov     w12, #'0'
    strb    w12, [x3]
    b       Ltb_u64_emit
Ltb_u64_lp:
    udiv    x12, x9, x5                 // xor edx,edx ; div r9
    msub    x2, x12, x5, x9
    mov     x9, x12
    add     w2, w2, #'0'
    sub     x3, x3, #1
    strb    w2, [x3]
    cbnz    x9, Ltb_u64_lp
Ltb_u64_emit:
    cmp     x3, x4
    b.hs    Ltb_u64_done
    ldrb    w9, [x3]                    // rax is 0 here: movzx == mov al
    strb    w9, [x21], #1
    add     x22, x22, #1
    add     x3, x3, #1
    b       Ltb_u64_emit
Ltb_u64_done:
    add     sp, sp, #32
    RET

// tb_f64_ndp(xmm0 = val, rdi = digits in 1..6)
tb_f64_ndp:
    PUSH    x19
    sub     sp, sp, #32
    mov     w19, w0                     // digits
    // Compute scale = 10^digits
    mov     x3, #1
    mov     w9, w19
Ltb_f64_ndp_pow:
    mov     x12, #10
    mul     x3, x3, x12
    subs    w9, w9, #1
    b.ne    Ltb_f64_ndp_pow

    scvtf   d1, x3
    fmul    d0, d0, d1
    TUI_LDD d17, Ltd_half
    fadd    d0, d0, d17
    TUI_CVTTSD2SI x9, d0
    tbz     x9, #63, Ltb_f64_ndp_pos    // jns
    mov     w9, #0
Ltb_f64_ndp_pos:
    udiv    x12, x9, x3                 // rax = int, rdx = frac
    msub    x2, x12, x3, x9
    mov     x9, x12
    str     x2, [sp, #16]               // save frac
    mov     x0, x9
    CALL    tb_u64

    TUI_CH  '.'

    ldr     x9, [sp, #16]               // frac
    mov     w3, w19                     // digits
    mov     x4, #10
Ltb_f64_ndp_dig:
    udiv    x12, x9, x4
    msub    x2, x12, x4, x9
    mov     x9, x12
    add     w2, w2, #'0'
    add     x12, sp, x3
    sturb   w2, [x12, #-1]              // [rsp + rcx - 1]
    subs    w3, w3, #1
    b.ne    Ltb_f64_ndp_dig

    mov     w3, #0
Ltb_f64_ndp_out:
    cmp     w3, w19
    b.hs    Ltb_f64_ndp_done
    ldrb    w9, [sp, x3]                // rax is 0 here: movzx == mov al
    strb    w9, [x21], #1
    add     x22, x22, #1
    add     w3, w3, #1
    b       Ltb_f64_ndp_out
Ltb_f64_ndp_done:
    add     sp, sp, #32
    POP     x19
    RET

// tb_row_start: reset r13=0, emit cyan "│ " (r13 -> 2)
tb_row_start:
    mov     x22, #0
    ADRG    x1, Lansi_lborder
    mov     w2, #2
    b       tb_utf8

// tb_row_end: pad spaces up to col 79, emit cyan "│\n" (r13 -> 80)
tb_row_end:
    TUI_A   Lansi_reset
Ltb_row_end_pad:
    cmp     x22, #79
    b.hs    Ltb_row_end_rborder
    TUI_CH  ' '
    b       Ltb_row_end_pad
Ltb_row_end_rborder:
    TUI_A   Lansi_rborder_nl
    add     x22, x22, #1
    RET

// tb_hline(rsi = left_glyph, rdx = right_glyph, ecx = add_nl)
tb_hline:
    PUSH    x19
    PUSH    x23
    mov     x19, x2                     // right_glyph
    mov     w23, w3                     // add_nl
    mov     x22, #0
    PUSH    x1
    TUI_A   Lansi_cyan
    POP     x1
    CALL    tb_ansi
    add     x22, x22, #1
    ADRG    x1, Lu_horiz
    mov     w3, #78
    CALL    tb_repeat_utf8
    mov     x1, x19
    CALL    tb_ansi
    add     x22, x22, #1
    TUI_A   Lansi_reset
    cbz     w23, Ltb_hline_done
    mov     w12, #10
    strb    w12, [x21], #1
Ltb_hline_done:
    POP     x23
    POP     x19
    RET

// ============================================================================
// BRAILLE PIXEL PLOTTER: set_braille_px(edi = px in 0..139, esi = py in 0..35)
// Clamps safely to [0..139] x [0..35]. Preserves all callee-saved regs + r8..r11
// (x4, x5, x10, x11)! Clobbers x0..x3, x9, x12.
// ============================================================================
set_braille_px:
    cmp     w0, #0
    b.ge    Lset_braille_px_px_lo
    mov     w0, #0
Lset_braille_px_px_lo:
    cmp     w0, #(PLOT_PX_W - 1)
    b.le    Lset_braille_px_px_hi
    mov     w0, #(PLOT_PX_W - 1)
Lset_braille_px_px_hi:
    cmp     w1, #0
    b.ge    Lset_braille_px_py_lo
    mov     w1, #0
Lset_braille_px_py_lo:
    cmp     w1, #(PLOT_PX_H - 1)
    b.le    Lset_braille_px_py_hi
    mov     w1, #(PLOT_PX_H - 1)
Lset_braille_px_py_hi:
    lsr     w9, w0, #1                  // cx = px / 2
    and     w3, w0, #1                  // dx = px & 1
    lsl     w3, w3, #2                  // dx * 4

    lsr     w2, w1, #2                  // cy = py / 4
    and     w1, w1, #3                  // dy = py & 3
    add     w3, w3, w1                  // dx*4 + dy

    mov     w12, #PLOT_COLS
    mul     w2, w2, w12
    add     w2, w2, w9                  // cy * 70 + cx
    ADRG    x9, Lbraille_bits
    ldrb    w3, [x9, x3]
    ADRG    x9, tui_braille
    ldrb    w12, [x9, x2]
    orr     w12, w12, w3
    strb    w12, [x9, x2]
    RET

// ============================================================================
// void tui_render(void)
// Builds complete 80x24 ANSI/UTF-8 frame into tui_out_buf and writes it at once.
// ============================================================================
tui_render:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #112                // x86: 104 (rounded up for alignment)
    // Locals:
    //   [sp + 0]  = y_min (f64)
    //   [sp + 8]  = y_max (f64)
    //   [sp + 16] = y_span (f64)
    //   [sp + 24] = cy (row 0..8)
    //   [sp + 32] = cx (col 0..69)
    //   [sp + 40] = has_prev (u64)
    //   [sp + 48] = prev_px (i64)
    //   [sp + 56] = prev_py (i64)
    //   [sp + 64] = cur_px (i64)
    //   [sp + 72] = cur_py (i64)
    //   [sp + 80] = sample scan ptr

    ADRG    x19, g_trn

    // ------------------------------------------------------------------------
    // PHASE 1: Rasterize train_loss curve & val_loss markers onto 70x9 canvas
    // ------------------------------------------------------------------------
    ADRG    x0, tui_braille
    mov     w9, #0
    mov     w3, #(PLOT_COLS * PLOT_ROWS)
Ltui_render_zb:
    add     x12, x0, x3
    sturb   wzr, [x12, #-1]
    subs    w3, w3, #1
    b.ne    Ltui_render_zb

    ADRG    x0, tui_val_mark
    mov     w3, #(PLOT_COLS * PLOT_ROWS)
Ltui_render_zv:
    add     x12, x0, x3
    sturb   wzr, [x12, #-1]
    subs    w3, w3, #1
    b.ne    Ltui_render_zv

    ADRG    x0, tui_bin_sum
    mov     w3, #PLOT_PX_W
Ltui_render_zbs:
    add     x12, x0, x3, lsl #3
    stur    xzr, [x12, #-8]
    subs    w3, w3, #1
    b.ne    Ltui_render_zbs

    ADRG    x0, tui_bin_cnt
    mov     w3, #PLOT_PX_W
Ltui_render_zbc:
    add     x12, x0, x3, lsl #2
    stur    wzr, [x12, #-4]
    subs    w3, w3, #1
    b.ne    Ltui_render_zbc

    // Find [lo, hi] across all train_hist and val_hist
    TUI_LDD d6, Ltd_big                 // lo = +1e9
    TUI_LDD d7, Ltd_neg_big             // hi = -1e9
    mov     w4, #0                      // any_pt = 0

    LDG     x3, tui_n_train
    ADRG    x0, tui_train_hist
    mov     w9, #0
Ltui_render_mm_tr:
    cmp     x9, x3
    b.hs    Ltui_render_mm_va_init
    ldr     s0, [x0, x9, lsl #2]
    fcvt    d0, s0
    fcmp    d6, d0                      // vminsd xmm6, xmm6, xmm0
    fcsel   d6, d6, d0, mi
    fcmp    d7, d0                      // vmaxsd xmm7, xmm7, xmm0
    fcsel   d7, d7, d0, gt
    mov     w4, #1
    add     x9, x9, #1
    b       Ltui_render_mm_tr

Ltui_render_mm_va_init:
    LDG     x3, tui_val_cnt
    ADRG    x0, tui_val_hist
    mov     w9, #0
Ltui_render_mm_va:
    cmp     x9, x3
    b.hs    Ltui_render_mm_done
    ldr     s0, [x0, x9, lsl #2]
    fcvt    d0, s0
    fcmp    d6, d0
    fcsel   d6, d6, d0, mi
    fcmp    d7, d0
    fcsel   d7, d7, d0, gt
    mov     w4, #1
    add     x9, x9, #1
    b       Ltui_render_mm_va

Ltui_render_mm_done:
    cbnz    w4, Ltui_render_mm_margin
    movi    d6, #0                      // default 0.0 .. 5.0
    TUI_LDD d7, Ltd_five
    b       Ltui_render_mm_store
Ltui_render_mm_margin:
    TUI_LDD d17, Ltd_margin
    fsub    d6, d6, d17                 // lo - 0.15
    movi    d0, #0
    fcmp    d6, d0                      // vmaxsd xmm6, xmm6, xmm0 (clamp >= 0)
    fcsel   d6, d6, d0, gt
    fadd    d7, d7, d17                 // hi + 0.15
    fsub    d0, d7, d6
    TUI_LDD d17, Ltd_min_span
    fcmp    d0, d17
    b.ge    Ltui_render_mm_store        // jae
    fadd    d7, d6, d17
Ltui_render_mm_store:
    str     d6, [sp, #0]                // y_min
    str     d7, [sp, #8]                // y_max
    fsub    d0, d7, d6
    str     d0, [sp, #16]               // y_span

    // Bin train_hist[0..n_train-1] into 140 horizontal sub-pixels
    ldr     x23, [x19, #TRN_STEPS]
    cmp     x23, #1
    b.ls    Ltui_render_denom_1
    sub     x23, x23, #1                // denom = max(1, total_steps - 1)
    b       Ltui_render_bin_start
Ltui_render_denom_1:
    mov     x23, #1
Ltui_render_bin_start:
    LDG     x24, tui_n_train
    ADRG    x4, tui_train_hist
    ADRG    x5, tui_bin_sum
    ADRG    x10, tui_bin_cnt
    mov     w3, #0                      // k = 0
Ltui_render_bin_lp:
    cmp     x3, x24
    b.hs    Ltui_render_plot_bins
    mov     x12, #(PLOT_PX_W - 1)
    mul     x9, x3, x12                 // k * 139
    udiv    x12, x9, x23                // px
    msub    x2, x12, x23, x9
    mov     x9, x12
    cmp     x9, #(PLOT_PX_W - 1)
    b.ls    Ltui_render_px_ok
    mov     x9, #(PLOT_PX_W - 1)
Ltui_render_px_ok:
    ldr     s0, [x4, x3, lsl #2]
    fcvt    d0, s0
    ldr     d17, [x5, x9, lsl #3]
    fadd    d0, d0, d17
    str     d0, [x5, x9, lsl #3]
    ldr     w12, [x10, x9, lsl #2]
    add     w12, w12, #1
    str     w12, [x10, x9, lsl #2]
    add     x3, x3, #1
    b       Ltui_render_bin_lp

Ltui_render_plot_bins:
    str     xzr, [sp, #40]              // has_prev = 0
    mov     w23, #0                     // px = 0
Ltui_render_pb_lp:
    cmp     x23, #PLOT_PX_W
    b.hs    Ltui_render_plot_vals
    ADRG    x10, tui_bin_cnt
    ldr     w9, [x10, x23, lsl #2]
    cbz     w9, Ltui_render_pb_next

    // avg = bin_sum[px] / bin_cnt[px]
    ADRG    x5, tui_bin_sum
    ldr     d0, [x5, x23, lsl #3]
    scvtf   d1, w9
    fdiv    d0, d0, d1
    // py = round((y_max - avg) / y_span * 35.0)
    ldr     d1, [sp, #8]
    fsub    d1, d1, d0
    ldr     d17, [sp, #16]
    fdiv    d1, d1, d17
    TUI_LDD d17, Ltd_35
    fmul    d1, d1, d17
    TUI_LDD d17, Ltd_half
    fadd    d1, d1, d17
    TUI_CVTTSD2SI x24, d1               // cur_py
    cmp     x24, #0
    b.ge    Ltui_render_py_c1
    mov     w24, #0
Ltui_render_py_c1:
    cmp     x24, #(PLOT_PX_H - 1)
    b.le    Ltui_render_py_c2
    mov     x24, #(PLOT_PX_H - 1)
Ltui_render_py_c2:
    str     x23, [sp, #64]              // cur_px
    str     x24, [sp, #72]              // cur_py

    // Plot current pixel
    mov     w0, w23
    mov     w1, w24
    CALL    set_braille_px

    // Connect from (prev_px, prev_py) to (cur_px, cur_py) with linear interp
    ldr     x12, [sp, #40]
    cbz     x12, Ltui_render_pb_save_prev

    ldr     x4, [sp, #64]
    ldr     x12, [sp, #48]
    sub     x4, x4, x12                 // dx >= 1
    ldr     x5, [sp, #72]
    ldr     x12, [sp, #56]
    sub     x5, x5, x12                 // dy (signed)
    mov     x10, x5
    tbz     x10, #63, Ltui_render_abs_ok
    neg     x10, x10                    // |dy|
Ltui_render_abs_ok:
    mov     x11, x4                     // steps = max(dx, |dy|)
    cmp     x10, x11
    b.le    Ltui_render_st_ok
    mov     x11, x10
Ltui_render_st_ok:
    cmp     x11, #1
    b.le    Ltui_render_pb_save_prev

    mov     x3, #1                      // s = 1 .. steps - 1
Ltui_render_line_lp:
    cmp     x3, x11
    b.hs    Ltui_render_pb_save_prev
    // ix = prev_px + (dx * s) / steps   (cqo ; idiv: truncating signed)
    mul     x9, x4, x3
    sdiv    x9, x9, x11
    ldr     x12, [sp, #48]
    add     x9, x9, x12
    mov     w0, w9
    // iy = prev_py + (dy * s) / steps
    mul     x9, x5, x3
    sdiv    x9, x9, x11
    ldr     x12, [sp, #56]
    add     x9, x9, x12
    mov     w1, w9
    PUSH    x3
    PUSH    x11
    CALL    set_braille_px
    POP     x11
    POP     x3
    add     x3, x3, #1
    b       Ltui_render_line_lp

Ltui_render_pb_save_prev:
    ldr     x9, [sp, #64]
    str     x9, [sp, #48]
    ldr     x9, [sp, #72]
    str     x9, [sp, #56]
    mov     x12, #1
    str     x12, [sp, #40]

Ltui_render_pb_next:
    add     x23, x23, #1
    b       Ltui_render_pb_lp

    // Plot val_loss diamond markers onto 70x9 cell grid
Ltui_render_plot_vals:
    ldr     x23, [x19, #TRN_STEPS]
    cmp     x23, #1
    b.hs    Ltui_render_vd_ok
    mov     x23, #1
Ltui_render_vd_ok:
    LDG     x24, tui_val_cnt
    ADRG    x4, tui_val_step
    ADRG    x5, tui_val_hist
    ADRG    x10, tui_val_mark
    mov     w3, #0
Ltui_render_pv_lp:
    cmp     x3, x24
    b.hs    Ltui_render_render_start
    ldr     x9, [x4, x3, lsl #3]        // v_step
    mov     x12, #(PLOT_COLS - 1)
    mul     x9, x9, x12                 // * 69
    udiv    x12, x9, x23                // cx
    msub    x2, x12, x23, x9
    mov     x9, x12
    cmp     x9, #(PLOT_COLS - 1)
    b.ls    Ltui_render_vcx_ok
    mov     x9, #(PLOT_COLS - 1)
Ltui_render_vcx_ok:
    mov     x11, x9                     // cx

    ldr     s0, [x5, x3, lsl #2]        // v_loss
    fcvt    d0, s0
    ldr     d1, [sp, #8]
    fsub    d1, d1, d0
    ldr     d17, [sp, #16]
    fdiv    d1, d1, d17
    TUI_LDD d17, Ltd_8
    fmul    d1, d1, d17
    TUI_LDD d17, Ltd_half
    fadd    d1, d1, d17
    TUI_CVTTSD2SI x9, d1                // cy in 0..8
    cmp     x9, #0
    b.ge    Ltui_render_vcy_1
    mov     w9, #0
Ltui_render_vcy_1:
    cmp     x9, #(PLOT_ROWS - 1)
    b.le    Ltui_render_vcy_2
    mov     x9, #(PLOT_ROWS - 1)
Ltui_render_vcy_2:
    mov     x12, #PLOT_COLS
    mul     x9, x9, x12
    add     x9, x9, x11
    mov     w12, #1
    strb    w12, [x10, x9]
    add     x3, x3, #1
    b       Ltui_render_pv_lp

    // ------------------------------------------------------------------------
    // PHASE 2: Render exact 80x24 ANSI/UTF-8 Frame into tui_out_buf
    // ------------------------------------------------------------------------
Ltui_render_render_start:
    ADRG    x21, tui_out_buf

    // Cursor home (zero flicker!)
    TUI_A   Lansi_home

    // === ROW 1: Top border ===
    ADRG    x1, Lu_tl
    ADRG    x2, Lu_tr
    mov     w3, #1
    CALL    tb_hline

    // === ROW 2: Title ===
    CALL    tb_row_start
    TUI_U   Ls_title_1, 13              // "asm-gpt-train"
    TUI_U   Ls_title_2, 29              // " │ 100% Pure AArch64 Assembly" (DEVIATION: x86 text was 28 cols)
    TUI_A   Lansi_dim
    TUI_S   Ls_title_3_txt
    CALL    tb_row_end

    // === ROW 3: Architecture Config ===
    CALL    tb_row_start
    TUI_S   Ls_cfg_l
    ldr     x0, [x19, #TRN_LAYERS]
    CALL    tb_u64
    TUI_S   Ls_cfg_d
    ldr     x0, [x19, #TRN_DIM]
    CALL    tb_u64
    TUI_S   Ls_cfg_h
    ldr     x0, [x19, #TRN_HEADS]
    CALL    tb_u64
    TUI_S   Ls_cfg_ff
    ldr     x0, [x19, #TRN_HIDDEN]
    CALL    tb_u64
    TUI_S   Ls_cfg_v
    ldr     x0, [x19, #TRN_VOCAB]
    CALL    tb_u64
    TUI_U   Ls_sep, 3
    TUI_S   Ls_cfg_p
    ldr     x0, [x19, #TRN_N_PARAMS]
    CALL    tb_u64
    TUI_U   Ls_sep, 3
    TUI_S   Ls_cfg_b
    ldr     x0, [x19, #TRN_BATCH]
    CALL    tb_u64
    TUI_S   Ls_cfg_t
    ldr     x0, [x19, #TRN_SEQ]
    CALL    tb_u64
    TUI_U   Ls_sep, 3
    TUI_S   Ls_cfg_thr
    LDG     x0, tui_threads
    CALL    tb_u64
    CALL    tb_row_end

    // === ROW 4: Divider ===
    ADRG    x1, Lu_ml
    ADRG    x2, Lu_mr
    mov     w3, #1
    CALL    tb_hline

    // === ROW 5: Chart Header & Legend ===
    CALL    tb_row_start
    TUI_A   Lansi_bold_w
    TUI_S   Ls_chart_hdr
    TUI_A   Lansi_reset
    ldr     x0, [x19, #TRN_STEPS]
    CALL    tb_u64
    TUI_S   Ls_chart_hdr2

    // Legend: red/yellow/green braille + " train   " + cyan diamond + " val"
    TUI_A   Lansi_red
    TUI_U   Lu_braille_full, 1
    TUI_A   Lansi_yel
    TUI_U   Lu_braille_full, 1
    TUI_A   Lansi_grn
    TUI_U   Lu_braille_full, 1
    TUI_A   Lansi_reset
    TUI_S   Ls_leg_tr
    TUI_A   Lansi_bcyan
    TUI_U   Lu_diamond, 1
    TUI_A   Lansi_reset
    TUI_S   Ls_leg_va

    LDG     x12, tui_has_val
    cbz     x12, Ltui_render_r5_end
    TUI_S   Ls_leg_best
    LDG     s0, tui_best_val
    fcvt    d0, s0
    mov     w0, #4
    CALL    tb_f64_ndp
Ltui_render_r5_end:
    CALL    tb_row_end

    // === ROWS 6..14: 9 Braille Chart Rows (cy = 0..8) ===
    str     xzr, [sp, #24]
Ltui_render_cy_lp:
    ldr     x23, [sp, #24]
    cmp     x23, #PLOT_ROWS
    b.hs    Ltui_render_row15

    CALL    tb_row_start                // r13 = 2

    // Even rows (0,2,4,6,8): print Y-axis tick label "X.XX ┤" (r13 -> 8)
    // Odd rows (1,3,5,7): print "     │" (r13 -> 8)
    tbnz    x23, #0, Ltui_render_y_odd
    // y_val = y_max - cy * y_span / 8.0
    scvtf   d0, x23
    ldr     d17, [sp, #16]
    fmul    d0, d0, d17
    TUI_LDD d17, Ltd_8
    fdiv    d0, d0, d17
    ldr     d1, [sp, #8]
    fsub    d0, d1, d0
    TUI_A   Lansi_dim
    mov     w0, #2
    CALL    tb_f64_ndp
Ltui_render_y_pad_e:
    cmp     x22, #7
    b.hs    Ltui_render_y_tick_e
    TUI_CH  ' '
    b       Ltui_render_y_pad_e
Ltui_render_y_tick_e:
    TUI_U   Lu_rtick, 1
    TUI_A   Lansi_reset
    b       Ltui_render_plot_row_cells

Ltui_render_y_odd:
    TUI_A   Lansi_dim
Ltui_render_y_pad_o:
    cmp     x22, #7
    b.hs    Ltui_render_y_tick_o
    TUI_CH  ' '
    b       Ltui_render_y_pad_o
Ltui_render_y_tick_o:
    TUI_U   Lu_vbar, 1
    TUI_A   Lansi_reset

Ltui_render_plot_row_cells:
    // Emit 70 plot cells for row r14 (r13: 8 -> 78)
    str     xzr, [sp, #32]
Ltui_render_cx_lp:
    ldr     x24, [sp, #32]
    cmp     x24, #PLOT_COLS
    b.hs    Ltui_render_cy_end

    mov     x12, #PLOT_COLS
    mul     x9, x23, x12
    add     x9, x9, x24                 // idx = cy*70 + cx

    ADRG    x3, tui_val_mark
    ldrb    w12, [x3, x9]
    cbz     w12, Ltui_render_chk_braille

    // Val marker: bold bright cyan ◆
    TUI_A   Lansi_bcyan
    TUI_U   Lu_diamond, 1
    TUI_A   Lansi_reset
    b       Ltui_render_cx_next

Ltui_render_chk_braille:
    ADRG    x3, tui_braille
    ldrb    w20, [x3, x9]
    cbz     w20, Ltui_render_empty_cell

    // Choose color by row height: 0..2 red, 3..5 yellow, 6..8 green
    cmp     x23, #2
    b.ls    Ltui_render_col_red
    cmp     x23, #5
    b.ls    Ltui_render_col_yel
    ADRG    x1, Lansi_grn
    b       Ltui_render_emit_br
Ltui_render_col_red:
    ADRG    x1, Lansi_red
    b       Ltui_render_emit_br
Ltui_render_col_yel:
    ADRG    x1, Lansi_yel
Ltui_render_emit_br:
    CALL    tb_ansi
    // Encode U+2800 + mask into 3 UTF-8 bytes: E2, A0|(m>>6), 80|(m&3F)
    mov     w12, #0xE2
    strb    w12, [x21]
    lsr     w9, w20, #6
    mov     w12, #0xA0
    orr     w9, w9, w12
    strb    w9, [x21, #1]
    and     w9, w20, #0x3F
    orr     w9, w9, #0x80
    strb    w9, [x21, #2]
    add     x21, x21, #3
    add     x22, x22, #1
    TUI_A   Lansi_reset
    b       Ltui_render_cx_next

Ltui_render_empty_cell:
    // Subtle horizontal grid dots on even rows every 4 cols
    tbnz    x23, #0, Ltui_render_emit_sp
    tst     x24, #3
    b.ne    Ltui_render_emit_sp
    TUI_A   Lansi_dim
    TUI_U   Lu_dot, 1
    TUI_A   Lansi_reset
    b       Ltui_render_cx_next
Ltui_render_emit_sp:
    TUI_CH  ' '

Ltui_render_cx_next:
    ldr     x12, [sp, #32]
    add     x12, x12, #1
    str     x12, [sp, #32]
    b       Ltui_render_cx_lp

Ltui_render_cy_end:
    CALL    tb_row_end
    ldr     x12, [sp, #24]
    add     x12, x12, #1
    str     x12, [sp, #24]
    b       Ltui_render_cy_lp

    // === ROW 15: X-axis with step ticks (0, mid, total_steps) ===
Ltui_render_row15:
    CALL    tb_row_start                // r13 = 2
    TUI_A   Lansi_dim
Ltui_render_r15_p0:
    cmp     x22, #7
    b.hs    Ltui_render_r15_corner
    TUI_CH  ' '
    b       Ltui_render_r15_p0
Ltui_render_r15_corner:
    TUI_U   Lu_bl_axis, 1               // r13 = 8
    TUI_S   Ls_x0                       // "step 0 " -> r13 = 15
Ltui_render_r15_h1:
    cmp     x22, #40
    b.hs    Ltui_render_r15_mid
    TUI_U   Lu_horiz, 1
    b       Ltui_render_r15_h1
Ltui_render_r15_mid:
    TUI_CH  ' '
    ldr     x0, [x19, #TRN_STEPS]
    lsr     x0, x0, #1                  // steps / 2
    CALL    tb_u64
    TUI_CH  ' '
Ltui_render_r15_h2:
    cmp     x22, #71
    b.hs    Ltui_render_r15_end_lbl
    TUI_U   Lu_horiz, 1
    b       Ltui_render_r15_h2
Ltui_render_r15_end_lbl:
    TUI_CH  ' '
    ldr     x0, [x19, #TRN_STEPS]
    CALL    tb_u64
    CALL    tb_row_end

    // === ROW 16: Divider ===
    ADRG    x1, Lu_ml
    ADRG    x2, Lu_mr
    mov     w3, #1
    CALL    tb_hline

    // === ROW 17: Step + Progress Bar (28 cols) + % + Elapsed ===
    CALL    tb_row_start
    TUI_A   Lansi_bold_w
    TUI_S   Ls_step_lbl
    LDG     x0, tui_cur_step1
    CALL    tb_u64
    TUI_CH  '/'
    ldr     x0, [x19, #TRN_STEPS]
    CALL    tb_u64
    TUI_A   Lansi_reset
    TUI_S   Ls_bar_open

    // filled = (cur_step1 * 28) / max(1, steps), pct = (cur_step1 * 100) / max(1, steps)
    ldr     x3, [x19, #TRN_STEPS]
    cbnz    x3, Ltui_render_st_nz
    mov     x3, #1
Ltui_render_st_nz:
    LDG     x9, tui_cur_step1
    mov     x12, #28
    mul     x9, x9, x12
    udiv    x12, x9, x3
    msub    x2, x12, x3, x9
    mov     x9, x12
    cmp     x9, #28
    b.ls    Ltui_render_fl_ok
    mov     x9, #28
Ltui_render_fl_ok:
    mov     x23, x9                     // filled
    mov     x24, #28
    sub     x24, x24, x23               // empty

    TUI_A   Lansi_grn
    ADRG    x1, Lu_block_full
    mov     x3, x23
    CALL    tb_repeat_utf8
    TUI_A   Lansi_dim
    ADRG    x1, Lu_block_empty
    mov     x3, x24
    CALL    tb_repeat_utf8
    TUI_A   Lansi_reset
    TUI_S   Ls_bar_close

    ldr     x3, [x19, #TRN_STEPS]
    cbnz    x3, Ltui_render_pct_nz
    mov     x3, #1
Ltui_render_pct_nz:
    LDG     x9, tui_cur_step1
    mov     x12, #100
    mul     x9, x9, x12
    udiv    x12, x9, x3
    msub    x2, x12, x3, x9
    mov     x9, x12
    mov     x0, x9
    CALL    tb_u64
    TUI_S   Ls_pct
    TUI_U   Ls_sep, 3
    TUI_S   Ls_elapsed
    LDG     x9, tui_elapsed_ns
    scvtf   d0, x9
    TUI_LDD d17, Ltd_1e9
    fdiv    d0, d0, d17
    mov     w0, #1
    CALL    tb_f64_ndp
    TUI_CH  's'
    CALL    tb_row_end

    // === ROW 18: Metrics (loss, val, best, gnorm, lr, tok/s) ===
    CALL    tb_row_start
    TUI_S   Ls_m_loss
    TUI_A   Lansi_bold_y
    LDG     s0, tui_last_loss
    fcvt    d0, s0
    mov     w0, #4
    CALL    tb_f64_ndp
    TUI_A   Lansi_reset

    TUI_S   Ls_m_val
    LDG     x12, tui_has_val
    cbz     x12, Ltui_render_m_no_val
    TUI_A   Lansi_bcyan
    LDG     s0, tui_last_val
    fcvt    d0, s0
    mov     w0, #4
    CALL    tb_f64_ndp
    TUI_A   Lansi_reset
    TUI_S   Ls_m_best
    TUI_A   Lansi_grn
    LDG     s0, tui_best_val
    fcvt    d0, s0
    mov     w0, #4
    CALL    tb_f64_ndp
    TUI_A   Lansi_reset
    b       Ltui_render_m_gnorm
Ltui_render_m_no_val:
    TUI_S   Ls_dash
    TUI_S   Ls_m_best
    TUI_S   Ls_dash

Ltui_render_m_gnorm:
    TUI_S   Ls_m_gnorm
    LDG     s0, tui_last_gnorm
    fcvt    d0, s0
    mov     w0, #2
    CALL    tb_f64_ndp

    TUI_S   Ls_m_lr
    LDG     s0, tui_last_lr
    fcvt    d0, s0
    mov     w0, #6
    CALL    tb_f64_ndp

    TUI_S   Ls_sp2
    LDG     x9, tui_step_ns
    cbz     x9, Ltui_render_tps_zero
    // NASM assembled `vcvtsi2sd xmm0, xmm0, [rbx + TRN_BT]` with a DWORD
    // memory operand (signed 32-bit); reproduce that exactly.
    ldr     w12, [x19, #TRN_BT]
    scvtf   d0, w12
    TUI_LDD d17, Ltd_1e9
    fmul    d0, d0, d17
    scvtf   d1, x9
    fdiv    d0, d0, d1
    TUI_CVTTSD2SI x0, d0
    b       Ltui_render_tps_emit
Ltui_render_tps_zero:
    mov     w0, #0
Ltui_render_tps_emit:
    TUI_A   Lansi_bold_g
    CALL    tb_u64
    TUI_S   Ls_tps
    CALL    tb_row_end

    // === ROW 19: Live Sample Section Divider ===
    mov     x22, #0
    TUI_A   Lansi_cyan
    TUI_U   Lu_ml, 1
    TUI_U   Lu_horiz, 1
    TUI_CH  ' '
    TUI_A   Lansi_bold_w
    TUI_S   Ls_samp_hdr
    LDG     x0, tui_sample_step
    CALL    tb_u64
    TUI_CH  ')'
    TUI_A   Lansi_cyan
    TUI_CH  ' '
Ltui_render_r19_h:
    cmp     x22, #79
    b.hs    Ltui_render_r19_end
    TUI_U   Lu_horiz, 1
    b       Ltui_render_r19_h
Ltui_render_r19_end:
    TUI_U   Lu_mr, 1
    TUI_A   Lansi_reset
    mov     w12, #10
    strb    w12, [x21], #1

    // === ROWS 20..23: 4 Lines of Live Generated Text Sample ===
    ADRG    x23, tui_sample_buf
    LDG     x24, tui_sample_len
    add     x20, x23, x24               // end ptr
    // Skip any leading newlines so line 1 isn't empty
Ltui_render_skip_nl:
    cmp     x23, x20
    b.hs    Ltui_render_samp_rows
    ldrb    w12, [x23]
    cmp     w12, #10
    b.ne    Ltui_render_samp_rows
    add     x23, x23, #1
    b       Ltui_render_skip_nl

Ltui_render_samp_rows:
    str     x23, [sp, #80]
    str     xzr, [sp, #24]              // line = 0..3
Ltui_render_srow_lp:
    ldr     x12, [sp, #24]
    cmp     x12, #4
    b.hs    Ltui_render_row24
    CALL    tb_row_start                // r13 = 2

    LDG     x12, tui_sample_len
    cbnz    x12, Ltui_render_srow_has_txt
    ldr     x12, [sp, #24]
    cbnz    x12, Ltui_render_srow_end
    TUI_A   Lansi_dim
    TUI_S   Ls_no_samp
    b       Ltui_render_srow_end

Ltui_render_srow_has_txt:
    TUI_A   Lansi_white
    ldr     x23, [sp, #80]
Ltui_render_schar_lp:
    cmp     x23, x20
    b.hs    Ltui_render_srow_save
    cmp     x22, #78                    // max 76 visible chars per line
    b.hs    Ltui_render_srow_save
    ldrb    w9, [x23]
    add     x23, x23, #1
    cmp     w9, #10                     // '\n' -> end this line!
    b.eq    Ltui_render_srow_save
    cmp     w9, #32
    b.lo    Ltui_render_schar_lp        // skip control chars (e.g. '\r', '\t')
    cmp     w9, #126
    b.hi    Ltui_render_schar_lp
    strb    w9, [x21], #1
    add     x22, x22, #1
    b       Ltui_render_schar_lp

Ltui_render_srow_save:
    str     x23, [sp, #80]
Ltui_render_srow_end:
    CALL    tb_row_end
    ldr     x12, [sp, #24]
    add     x12, x12, #1
    str     x12, [sp, #24]
    b       Ltui_render_srow_lp

    // === ROW 24: Bottom Border (NO trailing newline to prevent 80x24 scroll!) ===
Ltui_render_row24:
    ADRG    x1, Lu_bl
    ADRG    x2, Lu_br
    mov     w3, #0                      // add_nl = 0
    CALL    tb_hline

    // Flush entire frame with one sys_write_all
    ADRG    x1, tui_out_buf
    sub     x2, x21, x1
    mov     w0, #1
    CALL    sys_write_all

    add     sp, sp, #112
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// RODATA & BSS
// ============================================================================
    .section __TEXT,__const
    .p2align 4
Ltd_half:      .double 0.5
Ltd_five:      .double 5.0
Ltd_8:         .double 8.0
Ltd_35:        .double 35.0
Ltd_margin:    .double 0.15
Ltd_min_span:  .double 0.5
Ltd_big:       .double 1.0e9
Ltd_neg_big:   .double -1.0e9
Ltd_1e9:       .double 1000000000.0

// Braille bit lookup: [dx*4 + dy] for dx in {0,1}, dy in {0,1,2,3}
Lbraille_bits: .byte 0x01, 0x02, 0x04, 0x40, 0x08, 0x10, 0x20, 0x80

// ANSI control sequences
Lansi_enter:   .byte 27
               .ascii "[?25l"
               .byte 27
               .ascii "[2J"
               .byte 27
               .ascii "[H"
Lansi_enter_end:
Lansi_leave:   .byte 27
               .ascii "[25;1H"
               .byte 27
               .ascii "[?25h"
               .byte 10
Lansi_leave_end:
Lansi_home:    .byte 27
               .asciz "[H"
Lansi_reset:   .byte 27
               .asciz "[0m"
Lansi_cyan:    .byte 27
               .asciz "[36m"
Lansi_bcyan:   .byte 27
               .asciz "[1;96m"
Lansi_red:     .byte 27
               .asciz "[91m"
Lansi_yel:     .byte 27
               .asciz "[93m"
Lansi_grn:     .byte 27
               .asciz "[92m"
Lansi_bold_g:  .byte 27
               .asciz "[1;92m"
Lansi_bold_y:  .byte 27
               .asciz "[1;93m"
Lansi_bold_w:  .byte 27
               .asciz "[1;97m"
Lansi_white:   .byte 27
               .asciz "[97m"
Lansi_dim:     .byte 27
               .asciz "[90m"

Lansi_lborder:    .byte 27
                  .ascii "[36m"
                  .byte 0xE2, 0x94, 0x82, 27
                  .asciz "[0m "
Lansi_rborder_nl: .byte 27
                  .ascii "[36m"
                  .byte 0xE2, 0x94, 0x82, 27
                  .ascii "[0m"
                  .byte 10, 0

// UTF-8 box-drawing & chart glyphs
Lu_tl:           .byte 0xE2, 0x95, 0xAD, 0      // ╭
Lu_tr:           .byte 0xE2, 0x95, 0xAE, 0      // ╮
Lu_bl:           .byte 0xE2, 0x95, 0xB0, 0      // ╰
Lu_br:           .byte 0xE2, 0x95, 0xAF, 0      // ╯
Lu_ml:           .byte 0xE2, 0x94, 0x9C, 0      // ├
Lu_mr:           .byte 0xE2, 0x94, 0xA4, 0      // ┤
Lu_horiz:        .byte 0xE2, 0x94, 0x80, 0      // ─
Lu_vbar:         .byte 0xE2, 0x94, 0x82, 0      // │
Lu_rtick:        .byte 0xE2, 0x94, 0xA4, 0      // ┤
Lu_bl_axis:      .byte 0xE2, 0x94, 0x94, 0      // └
Lu_diamond:      .byte 0xE2, 0x97, 0x86, 0      // ◆
Lu_dot:          .byte 0xC2, 0xB7, 0            // ·
Lu_braille_full: .byte 0xE2, 0xA3, 0xBF, 0      // ⣿
Lu_block_full:   .byte 0xE2, 0x96, 0x88, 0      // █
Lu_block_empty:  .byte 0xE2, 0x96, 0x91, 0      // ░

// Labels
Ls_title_1:      .byte 27
                 .ascii "[1;96masm-gpt-train"
                 .byte 27
                 .asciz "[0m"
Ls_title_2:      .ascii " "
                 .byte 0xE2, 0x94, 0x82
                 .ascii " "
                 .byte 27
                 .ascii "[1;97m100% Pure AArch64 Assembly"
                 .byte 27
                 .asciz "[0m"
Ls_title_3_txt:  .asciz " (libSystem only, NEON)"   // DEVIATION: port banner
Ls_sep:          .ascii " "
                 .byte 0xE2, 0x94, 0x82
                 .asciz " "
Ls_cfg_l:        .asciz "L="
Ls_cfg_d:        .asciz " D="
Ls_cfg_h:        .asciz " H="
Ls_cfg_ff:       .asciz " FF="
Ls_cfg_v:        .asciz " V="
Ls_cfg_p:        .asciz "params="
Ls_cfg_b:        .asciz "B="
Ls_cfg_t:        .asciz " T="
Ls_cfg_thr:      .asciz "threads="
Ls_chart_hdr:    .asciz "Loss Curve (0.."
Ls_chart_hdr2:   .asciz ")    "
Ls_leg_tr:       .asciz " train   "
Ls_leg_va:       .asciz " val"
Ls_leg_best:     .asciz "    best_val="
Ls_x0:           .asciz "step 0 "
Ls_step_lbl:     .asciz "Step "
Ls_bar_open:     .asciz " ["
Ls_bar_close:    .asciz "] "
Ls_pct:          .asciz "%"
Ls_elapsed:      .asciz "elapsed "
Ls_m_loss:       .asciz "loss="
Ls_m_val:        .asciz "  val="
Ls_m_best:       .asciz "  best="
Ls_m_gnorm:      .asciz "  gnorm="
Ls_m_lr:         .asciz "  lr="
Ls_sp2:          .asciz "  "
Ls_tps:          .asciz " tok/s"
Ls_dash:         .asciz "----"
Ls_samp_hdr:     .asciz "Live Sample (step "
Ls_no_samp:      .asciz "(awaiting first sample...)"

// ---- zero-initialised storage ----
    BSS     g_sample_capture, 8
    BSS     tui_threads, 8
    BSS     tui_n_train, 8
    BSS     tui_cur_step1, 8
    BSS     tui_val_cnt, 8
    BSS     tui_has_val, 8
    BSS     tui_sample_len, 8
    BSS     tui_sample_step, 8
    BSS     tui_step_ns, 8
    BSS     tui_elapsed_ns, 8
    BSS     tui_last_loss, 4
    BSS     tui_last_val, 4
    BSS     tui_best_val, 4
    BSS     tui_last_gnorm, 4
    BSS     tui_last_lr, 4

    BSS     tui_train_hist, (MAX_TRAIN_HIST * 4), 6
    BSS     tui_val_step, (MAX_VAL_HIST * 8), 6
    BSS     tui_val_hist, (MAX_VAL_HIST * 4), 6
    BSS     tui_bin_sum, (PLOT_PX_W * 8), 6
    BSS     tui_bin_cnt, (PLOT_PX_W * 4), 6
    BSS     tui_braille, (PLOT_COLS * PLOT_ROWS), 6
    BSS     tui_val_mark, (PLOT_COLS * PLOT_ROWS), 6
    BSS     tui_sample_buf, MAX_SAMPLE_CAP, 6
    BSS     tui_out_buf, 32768, 6
