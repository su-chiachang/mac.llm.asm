// ============================================================================
// main.S — Phase 3 Mini-GPT Training & Inference CLI (AArch64 / Mach-O port of
// 03-minigpt-train/main.asm). Label-by-label translation; see train.h for the
// register map and the CALL/RET/SYS conventions.
//
// Features:
//   - Auto char-level vocabulary discovery (sorted unique bytes -> id_to_byte/byte_to_id)
//   - Automatic 90%/10% train/val split with deterministic validation eval
//   - Full AdamW training loop with linear warmup + cosine LR decay & grad clip
//   - Live train/val loss, grad norm, lr, step ms, tok/s & periodic text sampling
//   - Binary checkpoint save/load (.gptckpt) + --sample-only --prompt "..." mode
//   - --dump-debug <dir> for automated per-tensor PyTorch CPU gradient & AdamW check
// ============================================================================

#include "train.h"

// Imports (resolved at link time; listed for documentation):
//   g_trn, sys_openat_ro, sys_openat_wr, sys_close, sys_fstat, sys_mmap_file,
//   sys_mmap_anon, sys_munmap, sys_write_all, sys_clock_ns, sys_exit_group,
//   str_len, str_eq, parse_u64, write_cstr, write_u64, write_f64_2dp,
//   tp_init, tp_shutdown, rng_next_u64, compute_lr, gpt_init_layout,
//   gpt_init_weights, gpt_free, gpt_forward, gpt_backward, gpt_adamw_step,
//   gpt_sample, tui_isatty_stdout, tui_init, tui_record_train, tui_record_val,
//   tui_sample_begin, tui_sample_end, tui_render, tui_finish

    .text

// ---- argv matchers (NASM MATCH_VAL_* macros). x23 = r14 = current arg,
// x19 = rbx = arg index, x21 = r12 = argc, x22 = r13 = argv, x20 = rbp = g_trn.
// MATCH_VAL_STR flag, [rel global]
.macro MM_STR_G flag, sym
    mov     x0, x23
    ADRG    x1, \flag
    CALL    str_eq
    cbz     w9, Lmsg\@
    add     x19, x19, #1
    cmp     x19, x21
    b.hs    L_start_usage
    ldr     x9, [x22, x19, lsl #3]
    STG     x9, \sym
    b       L_start_arg_next
Lmsg\@:
.endm

// MATCH_VAL_U64 flag, [rbp + off]
.macro MM_U64_T flag, off
    mov     x0, x23
    ADRG    x1, \flag
    CALL    str_eq
    cbz     w9, Lmut\@
    add     x19, x19, #1
    cmp     x19, x21
    b.hs    L_start_usage
    ldr     x0, [x22, x19, lsl #3]
    CALL    parse_u64
    str     x9, [x20, #\off]
    b       L_start_arg_next
Lmut\@:
.endm

// MATCH_VAL_U64 flag, [rel global]
.macro MM_U64_G flag, sym
    mov     x0, x23
    ADRG    x1, \flag
    CALL    str_eq
    cbz     w9, Lmug\@
    add     x19, x19, #1
    cmp     x19, x21
    b.hs    L_start_usage
    ldr     x0, [x22, x19, lsl #3]
    CALL    parse_u64
    STG     x9, \sym
    b       L_start_arg_next
Lmug\@:
.endm

// MATCH_VAL_F32 flag, [rbp + off]
.macro MM_F32_T flag, off
    mov     x0, x23
    ADRG    x1, \flag
    CALL    str_eq
    cbz     w9, Lmft\@
    add     x19, x19, #1
    cmp     x19, x21
    b.hs    L_start_usage
    ldr     x0, [x22, x19, lsl #3]
    CALL    parse_f32_sci
    str     s0, [x20, #\off]
    b       L_start_arg_next
Lmft\@:
.endm

// MATCH_VAL_F32 flag, [rel global]
.macro MM_F32_G flag, sym
    mov     x0, x23
    ADRG    x1, \flag
    CALL    str_eq
    cbz     w9, Lmfg\@
    add     x19, x19, #1
    cmp     x19, x21
    b.hs    L_start_usage
    ldr     x0, [x22, x19, lsl #3]
    CALL    parse_f32_sci
    STG     s0, \sym
    b       L_start_arg_next
Lmfg\@:
.endm

// ============================================================================
// ENTRYPOINT
// dyld calls _main(argc = x0, argv = x1, envp = x2) with a 16-byte aligned sp.
// The x86 _start read argc from [rsp] into r12 and argv = rsp + 8 into r13;
// here they arrive in registers and go straight into x21 (r12) / x22 (r13).
// The program never returns to dyld: every path ends in sys_exit_group.
// ============================================================================
    .globl  _main
    .p2align 2
_main:
    mov     x21, x0                     // argc
    mov     x22, x1                     // argv
    // (and rsp, -16: sp is already 16-byte aligned on entry)

    // Initialize default configuration in g_trn and CLI opts
    ADRG    x20, g_trn
    mov     x12, #192
    str     x12, [x20, #TRN_DIM]
    mov     x12, #6
    str     x12, [x20, #TRN_LAYERS]
    str     x12, [x20, #TRN_HEADS]
    mov     x12, #512
    str     x12, [x20, #TRN_HIDDEN]
    mov     x12, #128
    str     x12, [x20, #TRN_SEQ]
    mov     x12, #16
    str     x12, [x20, #TRN_BATCH]
    mov     x12, #1500
    str     x12, [x20, #TRN_STEPS]
    mov     x12, #-1                    // sentinel = auto
    str     x12, [x20, #TRN_WARMUP]
    str     xzr, [x20, #TRN_SAMPLE_ONLY]
    mov     x12, #42
    str     x12, [x20, #TRN_RNG]

    MOVI    w9, 0x3727C5AC              // 1.0e-5f (rms_eps)
    str     w9, [x20, #TRN_RMS_EPS]
    MOVI    w9, 0x461C4000              // 10000.0f (rope_theta)
    str     w9, [x20, #TRN_ROPE_THETA]
    MOVI    w9, 0x3F800000              // 1.0f (grad_clip)
    str     w9, [x20, #TRN_GRAD_CLIP]
    MOVI    w9, 0x3A83126F              // 0.001f (lr)
    str     w9, [x20, #TRN_LR_MAX]
    MOVI    w9, 0x3DCCCCCD              // 0.1f (wd)
    str     w9, [x20, #TRN_WD]

    STG     xzr, opt_data
    STG     xzr, opt_save
    STG     xzr, opt_load
    STG     xzr, opt_dump_debug
    ADRG    x9, def_prompt
    STG     x9, opt_prompt
    STG     xzr, opt_threads            // 0 = auto-detect available CPUs
    mov     x12, #100
    STG     x12, opt_eval_every
    mov     x12, #20
    STG     x12, opt_eval_batches
    mov     x12, #50
    STG     x12, opt_log_every
    mov     x12, #250
    STG     x12, opt_sample_every
    mov     x12, #200
    STG     x12, opt_sample_tokens
    mov     x12, #42
    STG     x12, opt_seed
    STG     xzr, opt_tui_mode           // 0=auto (isatty), 1=--tui, 2=--plain
    STG     xzr, tui_active
    MOVI    w9, 0x3F4CCCCD              // 0.8f (temp)
    STG     w9, opt_temp
    MOVI    w9, 0x3F733333              // 0.95f (topp)
    STG     w9, opt_topp

    // Parse argv[1 .. argc-1]
    mov     x19, #1
L_start_arg_lp:
    cmp     x19, x21
    b.hs    L_start_args_done
    ldr     x23, [x22, x19, lsl #3]

    MM_STR_G flg_data,          opt_data
    MM_STR_G flg_save,          opt_save
    MM_STR_G flg_load,          opt_load
    MM_STR_G flg_prompt,        opt_prompt
    MM_STR_G flg_dump_debug,    opt_dump_debug

    MM_U64_T flg_steps,         TRN_STEPS
    MM_U64_T flg_batch,         TRN_BATCH
    MM_U64_T flg_seq,           TRN_SEQ
    MM_U64_T flg_dim,           TRN_DIM
    MM_U64_T flg_layers,        TRN_LAYERS
    MM_U64_T flg_heads,         TRN_HEADS
    MM_U64_T flg_hidden,        TRN_HIDDEN
    MM_U64_T flg_warmup,        TRN_WARMUP
    MM_U64_G flg_t,             opt_threads
    MM_U64_G flg_seed,          opt_seed
    MM_U64_G flg_eval_every,    opt_eval_every
    MM_U64_G flg_eval_batches,  opt_eval_batches
    MM_U64_G flg_log_every,     opt_log_every
    MM_U64_G flg_sample_every,  opt_sample_every
    MM_U64_G flg_sample_tokens, opt_sample_tokens

    MM_F32_T flg_lr,            TRN_LR_MAX
    MM_F32_T flg_wd,            TRN_WD
    MM_F32_T flg_grad_clip,     TRN_GRAD_CLIP
    MM_F32_G flg_temp,          opt_temp
    MM_F32_G flg_topp,          opt_topp

    // --sample-only
    mov     x0, x23
    ADRG    x1, flg_sample_only
    CALL    str_eq
    cbz     w9, L_start_chk_tui
    mov     x12, #1
    str     x12, [x20, #TRN_SAMPLE_ONLY]
    b       L_start_arg_next

L_start_chk_tui:
    mov     x0, x23
    ADRG    x1, flg_tui
    CALL    str_eq
    cbz     w9, L_start_chk_plain
    mov     x12, #1
    STG     x12, opt_tui_mode
    b       L_start_arg_next

L_start_chk_plain:
    mov     x0, x23
    ADRG    x1, flg_plain
    CALL    str_eq
    cbz     w9, L_start_chk_help
    mov     x12, #2
    STG     x12, opt_tui_mode
    b       L_start_arg_next

L_start_chk_help:
    mov     x0, x23
    ADRG    x1, flg_h
    CALL    str_eq
    cbnz    w9, L_start_usage
    mov     x0, x23
    ADRG    x1, flg_help
    CALL    str_eq
    cbnz    w9, L_start_usage

L_start_arg_next:
    add     x19, x19, #1
    b       L_start_arg_lp

L_start_args_done:
    // Kernels need D, head_dim and FF on a positive 16-float boundary, and H dividing D
    ldr     x9, [x20, #TRN_DIM]
    cbz     x9, L_start_err_shape
    tst     x9, #15
    b.ne    L_start_err_shape
    ldr     x3, [x20, #TRN_HEADS]
    cbz     x3, L_start_err_shape
    udiv    x12, x9, x3
    msub    x2, x12, x3, x9             // rdx = remainder
    mov     x9, x12                     // rax = quotient
    cbnz    x2, L_start_err_shape
    tst     x9, #15
    b.ne    L_start_err_shape
    ldr     x9, [x20, #TRN_HIDDEN]
    cbz     x9, L_start_err_shape
    tst     x9, #15
    b.ne    L_start_err_shape

    // The dump helpers build <dir>/<file> in 512-byte stack buffers
    LDG     x0, opt_dump_debug
    cbz     x0, L_start_dump_path_ok
    CALL    str_len
    cmp     x9, #(512 - 19)             // '/' + "final_weights.bin" + NUL
    b.hi    L_start_err_dump_path
L_start_dump_path_ok:

    // Set RNG seed (must be non-zero for xorshift64*)
    LDG     x9, opt_seed
    cbnz    x9, L_start_seed_ok
    mov     x9, #1
L_start_seed_ok:
    str     x9, [x20, #TRN_RNG]

    // Resolve auto warmup if unset: min(100, steps / 10)
    ldr     x9, [x20, #TRN_WARMUP]
    cmn     x9, #1
    b.ne    L_start_warmup_ok
    ldr     x9, [x20, #TRN_STEPS]
    mov     x3, #10
    udiv    x12, x9, x3
    msub    x2, x12, x3, x9
    mov     x9, x12
    cmp     x9, #100
    b.ls    L_start_store_wu
    mov     x9, #100
L_start_store_wu:
    str     x9, [x20, #TRN_WARMUP]
L_start_warmup_ok:

    // Initialize thread pool
    LDG     x0, opt_threads
    CALL    tp_init
    STG     x9, opt_threads

    // ========================================================================
    // SAMPLE-ONLY MODE (--load <ckpt> --sample-only [--prompt "..."])
    // ========================================================================
    ldr     x12, [x20, #TRN_SAMPLE_ONLY]
    cbz     x12, L_start_train_mode

    LDG     x0, opt_load
    cbz     x0, L_start_err_need_load
    mov     x12, #1
    str     x12, [x20, #TRN_BATCH]
    CALL    load_checkpoint
    cmp     x9, #0
    b.lt    L_start_err_ckpt

    LDG     x0, opt_prompt
    LDG     x1, opt_sample_tokens
    LDG     s0, opt_temp
    LDG     s1, opt_topp
    add     x2, x20, #TRN_RNG
    CALL    gpt_sample

    mov     w0, #1
    ADRG    x1, msg_nl
    mov     w2, #1
    CALL    sys_write_all

    CALL    tp_shutdown
    CALL    gpt_free
    mov     w0, #0
    CALL    sys_exit_group

    // ========================================================================
    // TRAINING MODE
    // ========================================================================
L_start_train_mode:
    LDG     x0, opt_data
    cbz     x0, L_start_usage

    // If --load provided, load checkpoint header + layout + weights first, then dataset
    LDG     x9, opt_load
    cbz     x9, L_start_fresh_init

    mov     x0, x9
    CALL    load_checkpoint
    cmp     x9, #0
    b.lt    L_start_err_ckpt

    LDG     x0, opt_data
    mov     w1, #1                      // keep loaded vocab
    CALL    load_dataset
    cmp     x9, #0
    b.lt    L_start_err_data
    b       L_start_ready_train

L_start_fresh_init:
    LDG     x0, opt_data
    mov     w1, #0                      // discover vocab from dataset
    CALL    load_dataset
    cmp     x9, #0
    b.lt    L_start_err_data

    CALL    gpt_init_layout
    cmp     x9, #0
    b.lt    L_start_err_oom

    CALL    gpt_init_weights

L_start_ready_train:
    // sample_batch reads T + 1 tokens from the start of a split, so each split it samples must hold them
    ldr     x9, [x20, #TRN_SEQ]
    ldr     x12, [x20, #TRN_TRAIN_LEN]
    cmp     x12, x9
    b.ls    L_start_err_data_short
    LDG     x12, opt_eval_every
    cbz     x12, L_start_data_len_ok
    LDG     x12, opt_dump_debug
    cbnz    x12, L_start_data_len_ok
    ldr     x12, [x20, #TRN_VAL_LEN]
    cmp     x12, x9
    b.ls    L_start_err_data_short
L_start_data_len_ok:

    // Decide whether live ANSI TUI is active:
    //   --dump-debug -> always plain
    //   --tui        -> force TUI on
    //   --plain      -> force plain
    //   default      -> auto-detect TTY (tui_isatty_stdout)
    STG     xzr, tui_active
    LDG     x12, opt_dump_debug
    cbnz    x12, L_start_tui_decided
    LDG     x9, opt_tui_mode
    cmp     x9, #1
    b.eq    L_start_tui_on
    cmp     x9, #2
    b.eq    L_start_tui_decided
    CALL    tui_isatty_stdout
    cbz     x9, L_start_tui_decided
L_start_tui_on:
    mov     x12, #1
    STG     x12, tui_active
L_start_tui_decided:

    LDG     x12, tui_active
    cbz     x12, L_start_plain_banner
    LDG     x0, opt_threads
    CALL    tui_init
    CALL    tui_render
    b       L_start_chk_dump_init
L_start_plain_banner:
    CALL    print_banner

L_start_chk_dump_init:
    // Optional: dump debug metadata + initial weights + fixed batch
    LDG     x12, opt_dump_debug
    cbz     x12, L_start_pre_eval

    LDG     x0, opt_dump_debug
    CALL    sys_mkdir

    // Sample the fixed batch used across all steps in --dump-debug mode
    mov     w0, #0                      // is_val = 0
    add     x1, x20, #TRN_RNG
    CALL    sample_batch

    CALL    dump_debug_init

L_start_pre_eval:
    // Step 0 pre-training val eval + sample (only when NOT in --dump-debug)
    LDG     x12, opt_dump_debug
    cbnz    x12, L_start_start_loop

    LDG     x12, opt_eval_every
    cbz     x12, L_start_pre_sample
    LDG     x0, opt_eval_batches
    CALL    eval_val_loss               // s0 = val_loss
    STG     s0, val_loss_tmp
    LDG     x12, tui_active
    cbz     x12, L_start_plain_init_val
    mov     w0, #0                      // step 0
    LDG     s0, val_loss_tmp
    CALL    tui_record_val
    CALL    tui_render
    b       L_start_pre_sample
L_start_plain_init_val:
    mov     w0, #1
    ADRG    x1, msg_init_val
    CALL    write_cstr
    LDG     s0, val_loss_tmp
    fcvt    d0, s0
    mov     w0, #1
    CALL    write_f64_4dp
    mov     w0, #1
    ADRG    x1, msg_nl
    mov     w2, #1
    CALL    sys_write_all

L_start_pre_sample:
    LDG     x12, opt_sample_every
    cbz     x12, L_start_start_loop
    mov     w0, #0                      // step 0
    CALL    print_sample_block

    // ========================================================================
    // MAIN TRAINING LOOP: step = 0 .. steps - 1
    // ========================================================================
L_start_start_loop:
    CALL    sys_clock_ns
    STG     x9, tm_train_start

    mov     w21, #0                     // step = 0
L_start_train_lp:
    ldr     x12, [x20, #TRN_STEPS]
    cmp     x21, x12
    b.hs    L_start_train_done
    str     x21, [x20, #TRN_CUR_STEP]

    CALL    sys_clock_ns
    STG     x9, tm_step_start

    // Compute LR for this step
    mov     x0, x21
    ldr     x1, [x20, #TRN_STEPS]
    ldr     x2, [x20, #TRN_WARMUP]
    ldr     s0, [x20, #TRN_LR_MAX]
    CALL    compute_lr
    STG     s0, cur_lr

    // Sample batch (unless --dump-debug keeps fixed batch)
    LDG     x12, opt_dump_debug
    cbnz    x12, L_start_do_fwd
    mov     w0, #0                      // is_val = 0
    add     x1, x20, #TRN_RNG
    CALL    sample_batch

L_start_do_fwd:
    ldr     x0, [x20, #TRN_BUF_BATCH_X]
    ldr     x1, [x20, #TRN_BUF_BATCH_Y]
    ldr     x2, [x20, #TRN_BATCH]
    ldr     x3, [x20, #TRN_SEQ]
    mov     w4, #1                      // compute_loss = 1
    mov     w5, #1                      // write_dlogits = 1
    CALL    gpt_forward
    str     s0, [x20, #TRN_LAST_LOSS]

    // Backward pass
    ldr     x0, [x20, #TRN_BUF_BATCH_X]
    CALL    gpt_backward

    // In --dump-debug mode: record loss/lr and dump step 0 raw gradients BEFORE clip/AdamW
    LDG     x12, opt_dump_debug
    cbz     x12, L_start_do_opt
    cmp     x21, #4096
    b.hs    L_start_chk_dbg_g0
    ADRG    x9, dbg_losses
    ldr     w3, [x20, #TRN_LAST_LOSS]
    str     w3, [x9, x21, lsl #2]
    ADRG    x9, dbg_lrs
    LDG     w3, cur_lr
    str     w3, [x9, x21, lsl #2]
L_start_chk_dbg_g0:
    cbnz    x21, L_start_do_opt
    CALL    dump_debug_step0_grads

L_start_do_opt:
    LDG     s0, cur_lr
    CALL    gpt_adamw_step

    CALL    sys_clock_ns
    STG     x9, tm_step_end

    // Determine if we should log, eval, or sample on this step
    add     x22, x21, #1                // step1 = step + 1
    mov     w23, #0                     // do_eval = 0
    mov     w24, #0                     // do_log = 0

    // Always log step 0 and final step
    cbz     x21, L_start_set_log
    ldr     x12, [x20, #TRN_STEPS]
    cmp     x22, x12
    b.eq    L_start_set_log
    LDG     x3, opt_log_every
    cbz     x3, L_start_chk_eval
    udiv    x12, x22, x3
    msub    x2, x12, x3, x22
    mov     x9, x12
    cbnz    x2, L_start_chk_eval
L_start_set_log:
    mov     w24, #1

L_start_chk_eval:
    LDG     x12, opt_dump_debug
    cbnz    x12, L_start_maybe_log
    LDG     x3, opt_eval_every
    cbz     x3, L_start_maybe_log
    ldr     x12, [x20, #TRN_STEPS]
    cmp     x22, x12
    b.eq    L_start_set_eval
    udiv    x12, x22, x3
    msub    x2, x12, x3, x22
    mov     x9, x12
    cbnz    x2, L_start_maybe_log
L_start_set_eval:
    mov     w23, #1
    mov     w24, #1

L_start_maybe_log:
    // Record metrics into TUI on every step when TUI is active
    LDG     x12, tui_active
    cbz     x12, L_start_plain_log_path

    // Evaluate val_loss if scheduled on this step
    cbz     w23, L_start_tui_rec_step
    LDG     x0, opt_eval_batches
    CALL    eval_val_loss
    STG     s0, val_loss_tmp
    mov     x0, x22                     // step1
    LDG     s0, val_loss_tmp
    CALL    tui_record_val

L_start_tui_rec_step:
    mov     x0, x21                     // step0
    ldr     s0, [x20, #TRN_LAST_LOSS]
    ldr     s1, [x20, #TRN_LAST_GNORM]
    ldr     s2, [x20, #TRN_LAST_LR]
    LDG     x1, tm_step_end
    LDG     x12, tm_step_start
    sub     x1, x1, x12                 // step_ns
    LDG     x2, tm_step_end
    LDG     x12, tm_train_start
    sub     x2, x2, x12                 // elapsed_ns
    CALL    tui_record_train
    CALL    tui_render
    b       L_start_chk_sample

L_start_plain_log_path:
    cbz     w24, L_start_chk_sample

    // Optionally evaluate val_loss
    cbz     w23, L_start_print_step
    LDG     x0, opt_eval_batches
    CALL    eval_val_loss
    STG     s0, val_loss_tmp

L_start_print_step:
    mov     x0, x22                     // display 1-based step (or 1..steps)
    mov     w1, w23                     // has_val
    CALL    print_step_line

L_start_chk_sample:
    LDG     x12, opt_dump_debug
    cbnz    x12, L_start_next_step
    LDG     x3, opt_sample_every
    cbz     x3, L_start_next_step
    ldr     x12, [x20, #TRN_STEPS]
    cmp     x22, x12
    b.eq    L_start_do_sample_blk
    udiv    x12, x22, x3
    msub    x2, x12, x3, x22
    mov     x9, x12
    cbnz    x2, L_start_next_step
L_start_do_sample_blk:
    mov     x0, x22
    CALL    print_sample_block

L_start_next_step:
    add     x21, x21, #1
    b       L_start_train_lp

L_start_train_done:
    CALL    sys_clock_ns
    STG     x9, tm_train_end

    // If TUI is active, render final frame & restore cursor below row 24
    LDG     x12, tui_active
    cbz     x12, L_start_chk_dbg_final
    CALL    tui_finish

L_start_chk_dbg_final:
    // Dump final debug artifacts if requested
    LDG     x12, opt_dump_debug
    cbz     x12, L_start_chk_save
    CALL    dump_debug_final

L_start_chk_save:
    // Save checkpoint if --save given
    LDG     x0, opt_save
    cbz     x0, L_start_print_summary
    CALL    save_checkpoint
    cmp     x9, #0
    b.lt    L_start_err_save
    mov     w0, #1
    ADRG    x1, msg_saved
    CALL    write_cstr
    mov     w0, #1
    LDG     x1, opt_save
    CALL    write_cstr
    mov     w0, #1
    ADRG    x1, msg_nl
    mov     w2, #1
    CALL    sys_write_all

L_start_print_summary:
    // Print total wall time & average throughput (steps * BT / wall_s)
    LDG     x9, tm_train_end
    LDG     x12, tm_train_start
    sub     x9, x9, x12
    cbnz    x9, L_start_tm_ok
    mov     x9, #1
L_start_tm_ok:
    scvtf   d0, x9                      // dt_ns
    STG     d0, tm_tmp

    mov     w0, #1
    ADRG    x1, msg_done_1
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x20, #TRN_STEPS]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_done_2
    CALL    write_cstr
    LDG     d0, tm_tmp
    LDG     d1, md_1e9
    fdiv    d0, d0, d1                  // seconds
    mov     w0, #1
    CALL    write_f64_2dp
    mov     w0, #1
    ADRG    x1, msg_done_3
    CALL    write_cstr

    // avg step ms = dt_ns / (steps * 1e6)
    LDG     d0, tm_tmp
    ldr     w12, [x20, #TRN_STEPS]      // NASM encodes the unsized mem operand as
    scvtf   d1, w12                     // a 32-bit (VEX.W0) signed int read
    LDG     d2, md_1e6
    fmul    d1, d1, d2
    fdiv    d0, d0, d1
    mov     w0, #1
    CALL    write_f64_2dp
    mov     w0, #1
    ADRG    x1, msg_done_4
    CALL    write_cstr

    // avg train tok/s = (steps * BT * 1e9) / dt_ns
    ldr     x9, [x20, #TRN_STEPS]
    ldr     x12, [x20, #TRN_BT]
    mul     x9, x9, x12
    scvtf   d0, x9
    LDG     d1, md_1e9
    fmul    d0, d0, d1
    LDG     d1, tm_tmp
    fdiv    d0, d0, d1
    mov     w0, #1
    CALL    write_f64_2dp
    mov     w0, #1
    ADRG    x1, msg_done_5
    CALL    write_cstr
    mov     w0, #1
    LDG     x1, opt_threads
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_close_nl
    CALL    write_cstr

    CALL    tp_shutdown
    CALL    gpt_free
    mov     w0, #0
    CALL    sys_exit_group

L_start_usage:
    mov     w0, #2
    ADRG    x1, msg_usage
    CALL    write_cstr
    mov     w0, #1
    CALL    sys_exit_group

L_start_err_need_load:
    mov     w0, #2
    ADRG    x1, msg_err_need_load
    CALL    write_cstr
    mov     w0, #2
    CALL    sys_exit_group

L_start_err_data:
    mov     w0, #2
    ADRG    x1, msg_err_data
    CALL    write_cstr
    mov     w0, #3
    CALL    sys_exit_group

L_start_err_data_short:
    mov     w0, #2
    ADRG    x1, msg_err_data_short
    CALL    write_cstr
    mov     w0, #3
    CALL    sys_exit_group

L_start_err_ckpt:
    mov     w0, #2
    ADRG    x1, msg_err_ckpt
    CALL    write_cstr
    mov     w0, #4
    CALL    sys_exit_group

L_start_err_save:
    mov     w0, #2
    ADRG    x1, msg_err_save
    CALL    write_cstr
    mov     w0, #5
    CALL    sys_exit_group

L_start_err_oom:
    mov     w0, #2
    ADRG    x1, msg_err_oom
    CALL    write_cstr
    mov     w0, #6
    CALL    sys_exit_group

L_start_err_shape:
    mov     w0, #2
    ADRG    x1, msg_err_shape
    CALL    write_cstr
    mov     w0, #7
    CALL    sys_exit_group

L_start_err_dump_path:
    mov     w0, #2
    ADRG    x1, msg_err_dump_path
    CALL    write_cstr
    mov     w0, #8
    CALL    sys_exit_group

// ============================================================================
// DATASET LOADER, VOCAB DISCOVERY, BATCH SAMPLER & VAL EVAL
// ============================================================================

// int64 load_dataset(const char *path, int keep_vocab)
    .p2align 2
load_dataset:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #432                // STAT_SIZE + 256 (present) + pad, 16B multiple
    mov     w21, w1                     // keep_vocab
    ADRG    x19, g_trn

    CALL    sys_openat_ro
    cmp     x9, #0
    b.lt    Lload_dataset_err
    mov     x22, x9                     // fd

    mov     x0, x22
    mov     x1, sp                      // statbuf
    CALL    sys_fstat
    cmp     x9, #0
    b.lt    Lload_dataset_err_close
    ldr     x23, [sp, #STAT_ST_SIZE]    // data_size
    cmp     x23, #16
    b.lo    Lload_dataset_err_close

    mov     x0, x23
    mov     x1, x22
    CALL    sys_mmap_file
    mov     x24, x9                     // data_mmap
    mov     x0, x22
    CALL    sys_close
    cmp     x24, #0
    b.lt    Lload_dataset_err

    str     x23, [x19, #TRN_DATA_SIZE]

    cbnz    w21, Lload_dataset_encode

    // Discover sorted unique bytes in dataset
    add     x0, sp, #STAT_SIZE          // present[256]
    mov     w9, #0
    mov     w3, #32
Lload_dataset_clr_pres:
    sub     x12, x3, #1
    str     x9, [x0, x12, lsl #3]
    subs    w3, w3, #1
    b.ne    Lload_dataset_clr_pres

    mov     x3, #0
Lload_dataset_scan_lp:
    cmp     x3, x23
    b.hs    Lload_dataset_build_vocab
    ldrb    w9, [x24, x3]
    mov     w12, #1
    strb    w12, [x0, x9]
    add     x3, x3, #1
    b       Lload_dataset_scan_lp

Lload_dataset_build_vocab:
    // Fill byte_to_id[0..255] = 0xFF
    mov     w3, #0
Lload_dataset_fill_ff:
    cmp     w3, #256
    b.hs    Lload_dataset_assign_ids
    add     x12, x19, x3
    mov     w13, #0xFF
    strb    w13, [x12, #TRN_BYTE_TO_ID]
    add     w3, w3, #1
    b       Lload_dataset_fill_ff

Lload_dataset_assign_ids:
    mov     w3, #0                      // byte b = 0..255
    mov     w2, #0                      // vocab_id v = 0
Lload_dataset_id_lp:
    cmp     w3, #256
    b.hs    Lload_dataset_vocab_done
    ldrb    w12, [x0, x3]
    cbz     w12, Lload_dataset_id_next
    add     x12, x19, x2
    strb    w3, [x12, #TRN_ID_TO_BYTE]
    add     x12, x19, x3
    strb    w2, [x12, #TRN_BYTE_TO_ID]
    add     w2, w2, #1
Lload_dataset_id_next:
    add     w3, w3, #1
    b       Lload_dataset_id_lp
Lload_dataset_vocab_done:
    str     x2, [x19, #TRN_VOCAB]

Lload_dataset_encode:
    // Allocate encoded token array (uint8[data_size])
    mov     x0, x23
    CALL    sys_mmap_anon
    cmp     x9, #0
    b.lt    Lload_dataset_release_source
    str     x9, [x19, #TRN_TOK_IDS]

    mov     x3, #0
Lload_dataset_enc_lp:
    cmp     x3, x23
    b.hs    Lload_dataset_split
    ldrb    w2, [x24, x3]
    BYTE_TO_TOKEN w2, x2
    strb    w2, [x9, x3]
    add     x3, x3, #1
    b       Lload_dataset_enc_lp

Lload_dataset_split:
    // 90% train / 10% val
    mov     x12, #9
    mul     x9, x23, x12
    mov     x3, #10
    udiv    x12, x9, x3
    msub    x2, x12, x3, x9
    mov     x9, x12
    str     x9, [x19, #TRN_TRAIN_LEN]
    sub     x3, x23, x9
    str     x3, [x19, #TRN_VAL_LEN]

    mov     x9, #0
Lload_dataset_release_source:
    mov     x21, x9                     // preserve import result across munmap
    mov     x0, x24
    mov     x1, x23
    CALL    sys_munmap
    mov     x9, x21
    b       Lload_dataset_ret
Lload_dataset_err_close:
    mov     x0, x22
    CALL    sys_close
Lload_dataset_err:
    mov     x9, #-1
Lload_dataset_ret:
    add     sp, sp, #432
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// void sample_batch(uint64 is_val, uint64 *rng_ptr)
// x0 = is_val (0=train, 1=val), x1 = rng_ptr
    .p2align 2
sample_batch:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #16

    ADRG    x19, g_trn
    mov     x20, x1                     // rng_ptr
    ldr     x21, [x19, #TRN_TOK_IDS]
    ldr     x22, [x19, #TRN_TRAIN_LEN]
    cbz     x0, Lsample_batch_src_ok
    add     x21, x21, x22
    ldr     x22, [x19, #TRN_VAL_LEN]
Lsample_batch_src_ok:
    ldr     x23, [x19, #TRN_SEQ]        // T
    cbz     x23, L_start_err_data
    subs    x22, x22, x23               // number of legal starts = len - T
    b.ls    L_start_err_data            // need T inputs and one more target byte
    ldr     x4, [x19, #TRN_BUF_BATCH_X]
    ldr     x5, [x19, #TRN_BUF_BATCH_Y]
    mov     w24, #0                     // b = 0
Lsample_batch_b_lp:
    ldr     x12, [x19, #TRN_BATCH]
    cmp     x24, x12
    b.hs    Lsample_batch_done
    mov     x0, x20
    CALL    rng_next_u64
    udiv    x12, x9, x22
    msub    x2, x12, x22, x9            // rdx = start in [0, len - T)
    mov     x9, x12
    add     x1, x21, x2                 // src ptr
    mov     w3, #0
Lsample_batch_t_lp:
    cmp     x3, x23
    b.hs    Lsample_batch_b_next
    ldrb    w9, [x1, x3]
    str     w9, [x4, x3, lsl #2]
    add     x12, x1, x3
    ldrb    w9, [x12, #1]
    str     w9, [x5, x3, lsl #2]
    add     x3, x3, #1
    b       Lsample_batch_t_lp
Lsample_batch_b_next:
    lsl     x9, x23, #2
    add     x4, x4, x9
    add     x5, x5, x9
    add     x24, x24, #1
    b       Lsample_batch_b_lp
Lsample_batch_done:
    add     sp, sp, #16
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// float eval_val_loss(uint64 n_batches) -> s0
// Deterministic validation evaluation (fixed local RNG seed every call!).
    .p2align 2
eval_val_loss:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    sub     sp, sp, #32
    // [sp + 0] = val_rng
    // [sp + 8] = sum_loss (f64)
    mov     x21, x0                     // n_batches
    cbnz    x21, Leval_val_loss_nb_ok
    mov     x21, #1
Leval_val_loss_nb_ok:
    MOVQ    x9, 0x123456789ABCDEF0
    str     x9, [sp, #0]
    movi    v0.2d, #0
    str     d0, [sp, #8]

    ADRG    x19, g_trn
    mov     w22, #0
Leval_val_loss_lp:
    cmp     x22, x21
    b.hs    Leval_val_loss_done
    mov     w0, #1                      // is_val = 1
    mov     x1, sp                      // &val_rng
    CALL    sample_batch

    ldr     x0, [x19, #TRN_BUF_BATCH_X]
    ldr     x1, [x19, #TRN_BUF_BATCH_Y]
    ldr     x2, [x19, #TRN_BATCH]
    ldr     x3, [x19, #TRN_SEQ]
    mov     w4, #1                      // compute_loss = 1
    mov     w5, #0                      // write_dlogits = 0
    CALL    gpt_forward
    fcvt    d0, s0
    ldr     d1, [sp, #8]
    fadd    d0, d0, d1
    str     d0, [sp, #8]
    add     x22, x22, #1
    b       Leval_val_loss_lp
Leval_val_loss_done:
    ldr     d0, [sp, #8]
    scvtf   d1, x21
    fdiv    d0, d0, d1
    fcvt    s0, d0
    add     sp, sp, #32
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// CHECKPOINT SAVE / LOAD (.gptckpt)
// ============================================================================

// int64 save_checkpoint(const char *path)
    .p2align 2
save_checkpoint:
    PUSH    x19
    PUSH    x21
    sub     sp, sp, #(CKPT_HDR_SIZE + 16)
    ADRG    x19, g_trn

    CALL    sys_openat_wr
    cmp     x9, #0
    b.lt    Lsave_checkpoint_err
    mov     x21, x9                     // fd

    // Zero 64B header
    mov     w9, #0
    mov     w3, #8
Lsave_checkpoint_zh:
    sub     x12, x3, #1
    str     x9, [sp, x12, lsl #3]
    subs    w3, w3, #1
    b.ne    Lsave_checkpoint_zh

    MOVI    w12, CKPT_MAGIC
    str     w12, [sp, #CHDR_MAGIC]
    mov     w12, #CKPT_VERSION
    str     w12, [sp, #CHDR_VERSION]
    ldr     w9, [x19, #TRN_VOCAB]
    str     w9, [sp, #CHDR_VOCAB]
    ldr     w9, [x19, #TRN_DIM]
    str     w9, [sp, #CHDR_DIM]
    ldr     w9, [x19, #TRN_LAYERS]
    str     w9, [sp, #CHDR_LAYERS]
    ldr     w9, [x19, #TRN_HEADS]
    str     w9, [sp, #CHDR_HEADS]
    ldr     w9, [x19, #TRN_HIDDEN]
    str     w9, [sp, #CHDR_HIDDEN]
    ldr     w9, [x19, #TRN_SEQ]
    str     w9, [sp, #CHDR_SEQ]
    ldr     x9, [x19, #TRN_CUR_STEP]
    add     x9, x9, #1
    str     x9, [sp, #CHDR_STEP]
    ldr     x9, [x19, #TRN_N_PARAMS]
    str     x9, [sp, #CHDR_N_PARAMS]
    ldr     w9, [x19, #TRN_RMS_EPS]
    str     w9, [sp, #CHDR_RMS_EPS]
    ldr     w9, [x19, #TRN_ROPE_THETA]
    str     w9, [sp, #CHDR_ROPE_THETA]

    // Write 64B header
    mov     w0, w21
    mov     x1, sp
    mov     w2, #CKPT_HDR_SIZE
    CALL    sys_write_all
    cmp     x9, #0
    b.lt    Lsave_checkpoint_err_close

    // Write 512B vocab tables (id_to_byte + byte_to_id are contiguous in g_trn!)
    mov     w0, w21
    add     x1, x19, #TRN_ID_TO_BYTE
    mov     w2, #CKPT_VOCAB_SIZE_B
    CALL    sys_write_all
    cmp     x9, #0
    b.lt    Lsave_checkpoint_err_close

    // Write n_params * 4 bytes of FP32 weights
    mov     w0, w21
    ldr     x1, [x19, #TRN_PARAMS]
    ldr     x2, [x19, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    CALL    sys_write_all
    cmp     x9, #0
    b.lt    Lsave_checkpoint_err_close

    mov     x0, x21
    CALL    sys_close
    mov     w9, #0
    b       Lsave_checkpoint_ret

Lsave_checkpoint_err_close:
    mov     x0, x21
    CALL    sys_close
Lsave_checkpoint_err:
    mov     x9, #-1
Lsave_checkpoint_ret:
    add     sp, sp, #(CKPT_HDR_SIZE + 16)
    POP     x21
    POP     x19
    RET

// int64 load_checkpoint(const char *path)
    .p2align 2
load_checkpoint:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    PUSH    x23
    sub     sp, sp, #(STAT_SIZE + 16)
    ADRG    x19, g_trn

    CALL    sys_openat_ro
    cmp     x9, #0
    b.lt    Lload_checkpoint_err
    mov     x21, x9                     // fd

    mov     x0, x21
    mov     x1, sp
    CALL    sys_fstat
    cmp     x9, #0
    b.lt    Lload_checkpoint_err_close
    ldr     x22, [sp, #STAT_ST_SIZE]    // file size
    cmp     x22, #(CKPT_HDR_SIZE + CKPT_VOCAB_SIZE_B)
    b.lo    Lload_checkpoint_err_close

    mov     x0, x22
    mov     x1, x21
    CALL    sys_mmap_file
    mov     x23, x9                     // base
    mov     x0, x21
    CALL    sys_close
    cmp     x23, #0
    b.lt    Lload_checkpoint_err

    // Verify header
    ldr     w12, [x23, #CHDR_MAGIC]
    MOVI    w13, CKPT_MAGIC
    cmp     w12, w13
    b.ne    Lload_checkpoint_err_unmap
    ldr     w12, [x23, #CHDR_VERSION]
    cmp     w12, #CKPT_VERSION
    b.ne    Lload_checkpoint_err_unmap

    ldr     w9, [x23, #CHDR_VOCAB]
    str     x9, [x19, #TRN_VOCAB]
    ldr     w9, [x23, #CHDR_DIM]
    str     x9, [x19, #TRN_DIM]
    ldr     w9, [x23, #CHDR_LAYERS]
    str     x9, [x19, #TRN_LAYERS]
    ldr     w9, [x23, #CHDR_HEADS]
    str     x9, [x19, #TRN_HEADS]
    ldr     w9, [x23, #CHDR_HIDDEN]
    str     x9, [x19, #TRN_HIDDEN]
    ldr     w9, [x23, #CHDR_SEQ]
    str     x9, [x19, #TRN_SEQ]
    ldr     w9, [x23, #CHDR_RMS_EPS]
    str     w9, [x19, #TRN_RMS_EPS]
    ldr     w9, [x23, #CHDR_ROPE_THETA]
    str     w9, [x19, #TRN_ROPE_THETA]

    // Refuse a header save_checkpoint cannot write: V outside the 256-entry
    // byte tables, T = 0, or a shape the command line rejects
    ldr     x9, [x19, #TRN_VOCAB]
    sub     x9, x9, #1
    cmp     x9, #255
    b.hi    Lload_checkpoint_err_unmap
    ldr     x12, [x19, #TRN_SEQ]
    cbz     x12, Lload_checkpoint_err_unmap
    ldr     x9, [x19, #TRN_DIM]
    cbz     x9, Lload_checkpoint_err_unmap
    tst     x9, #15
    b.ne    Lload_checkpoint_err_unmap
    ldr     x3, [x19, #TRN_HEADS]
    cbz     x3, Lload_checkpoint_err_unmap
    udiv    x12, x9, x3
    msub    x2, x12, x3, x9
    mov     x9, x12
    cbnz    x2, Lload_checkpoint_err_unmap
    tst     x9, #15
    b.ne    Lload_checkpoint_err_unmap
    ldr     x9, [x19, #TRN_HIDDEN]
    cbz     x9, Lload_checkpoint_err_unmap
    tst     x9, #15
    b.ne    Lload_checkpoint_err_unmap

    // Copy 512B vocab tables
    add     x0, x19, #TRN_ID_TO_BYTE
    add     x1, x23, #CKPT_HDR_SIZE
    mov     w3, #64
Lload_checkpoint_cp_voc:
    sub     x12, x3, #1
    ldr     x9, [x1, x12, lsl #3]
    str     x9, [x0, x12, lsl #3]
    subs    w3, w3, #1
    b.ne    Lload_checkpoint_cp_voc

    // Initialize model layout matching checkpoint dims
    CALL    gpt_init_layout
    cmp     x9, #0
    b.lt    Lload_checkpoint_err_unmap

    // Verify n_params & file size
    ldr     x9, [x19, #TRN_N_PARAMS]
    ldr     x12, [x23, #CHDR_N_PARAMS]
    cmp     x9, x12
    b.ne    Lload_checkpoint_err_unmap
    lsl     x9, x9, #2                  // weight bytes
    add     x3, x9, #(CKPT_HDR_SIZE + CKPT_VOCAB_SIZE_B)
    cmp     x22, x3
    b.lo    Lload_checkpoint_err_unmap

    // Copy weights into g_trn.params
    ldr     x0, [x19, #TRN_PARAMS]
    add     x1, x23, #(CKPT_HDR_SIZE + CKPT_VOCAB_SIZE_B)
    mov     x3, #0
Lload_checkpoint_cp_w:
    cmp     x3, x9
    b.hs    Lload_checkpoint_cp_done
    ldr     w2, [x1, x3]
    str     w2, [x0, x3]
    add     x3, x3, #4
    b       Lload_checkpoint_cp_w
Lload_checkpoint_cp_done:

    mov     x0, x23
    mov     x1, x22
    CALL    sys_munmap
    mov     w9, #0
    b       Lload_checkpoint_ret

Lload_checkpoint_err_unmap:
    mov     x0, x23
    mov     x1, x22
    CALL    sys_munmap
    b       Lload_checkpoint_err
Lload_checkpoint_err_close:
    mov     x0, x21
    CALL    sys_close
Lload_checkpoint_err:
    mov     x9, #-1
Lload_checkpoint_ret:
    add     sp, sp, #(STAT_SIZE + 16)
    POP     x23
    POP     x22
    POP     x21
    POP     x19
    RET

// ============================================================================
// DEBUG DUMP HELPERS (--dump-debug <dir> for PyTorch CPU Verification)
// ============================================================================

// void dump_debug_init(void) — writes meta.bin, init_weights.bin, batch_x.bin, batch_y.bin
    .p2align 2
dump_debug_init:
    PUSH    x19
    sub     sp, sp, #576                // 64B meta + 512B pathbuf
    ADRG    x19, g_trn

    // Pack 64B meta struct at [sp + 0]
    ldr     w9, [x19, #TRN_VOCAB]
    str     w9, [sp, #0]
    ldr     w9, [x19, #TRN_DIM]
    str     w9, [sp, #4]
    ldr     w9, [x19, #TRN_LAYERS]
    str     w9, [sp, #8]
    ldr     w9, [x19, #TRN_HEADS]
    str     w9, [sp, #12]
    ldr     w9, [x19, #TRN_HIDDEN]
    str     w9, [sp, #16]
    ldr     w9, [x19, #TRN_SEQ]
    str     w9, [sp, #20]
    ldr     w9, [x19, #TRN_BATCH]
    str     w9, [sp, #24]
    ldr     w9, [x19, #TRN_STEPS]
    str     w9, [sp, #28]
    ldr     x9, [x19, #TRN_N_PARAMS]
    str     x9, [sp, #32]
    ldr     w9, [x19, #TRN_LR_MAX]
    str     w9, [sp, #40]
    ldr     w9, [x19, #TRN_WD]
    str     w9, [sp, #44]
    ldr     w9, [x19, #TRN_GRAD_CLIP]
    str     w9, [sp, #48]
    ldr     w9, [x19, #TRN_RMS_EPS]
    str     w9, [sp, #52]
    ldr     w9, [x19, #TRN_ROPE_THETA]
    str     w9, [sp, #56]
    ldr     w9, [x19, #TRN_WARMUP]
    str     w9, [sp, #60]

    add     x0, sp, #64
    LDG     x1, opt_dump_debug
    ADRG    x2, dbg_f_meta
    CALL    join_path
    add     x0, sp, #64
    mov     x1, sp
    mov     w2, #64
    CALL    write_file_raw

    add     x0, sp, #64
    LDG     x1, opt_dump_debug
    ADRG    x2, dbg_f_init_w
    CALL    join_path
    add     x0, sp, #64
    ldr     x1, [x19, #TRN_PARAMS]
    ldr     x2, [x19, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    CALL    write_file_raw

    add     x0, sp, #64
    LDG     x1, opt_dump_debug
    ADRG    x2, dbg_f_bx
    CALL    join_path
    add     x0, sp, #64
    ldr     x1, [x19, #TRN_BUF_BATCH_X]
    ldr     x2, [x19, #TRN_BT]
    lsl     x2, x2, #2
    CALL    write_file_raw

    add     x0, sp, #64
    LDG     x1, opt_dump_debug
    ADRG    x2, dbg_f_by
    CALL    join_path
    add     x0, sp, #64
    ldr     x1, [x19, #TRN_BUF_BATCH_Y]
    ldr     x2, [x19, #TRN_BT]
    lsl     x2, x2, #2
    CALL    write_file_raw

    add     sp, sp, #576
    POP     x19
    RET

    .p2align 2
dump_debug_step0_grads:
    PUSH    x19
    sub     sp, sp, #512
    ADRG    x19, g_trn
    mov     x0, sp
    LDG     x1, opt_dump_debug
    ADRG    x2, dbg_f_g0
    CALL    join_path
    mov     x0, sp
    ldr     x1, [x19, #TRN_GRADS]
    ldr     x2, [x19, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    CALL    write_file_raw
    add     sp, sp, #512
    POP     x19
    RET

    .p2align 2
dump_debug_final:
    PUSH    x19
    sub     sp, sp, #512
    ADRG    x19, g_trn

    mov     x0, sp
    LDG     x1, opt_dump_debug
    ADRG    x2, dbg_f_losses
    CALL    join_path
    mov     x0, sp
    ADRG    x1, dbg_losses
    ldr     x2, [x19, #TRN_STEPS]
    cmp     x2, #4096
    b.ls    Ldump_debug_final_dl_ok
    mov     x2, #4096
Ldump_debug_final_dl_ok:
    lsl     x2, x2, #2
    CALL    write_file_raw

    mov     x0, sp
    LDG     x1, opt_dump_debug
    ADRG    x2, dbg_f_lrs
    CALL    join_path
    mov     x0, sp
    ADRG    x1, dbg_lrs
    ldr     x2, [x19, #TRN_STEPS]
    cmp     x2, #4096
    b.ls    Ldump_debug_final_dr_ok
    mov     x2, #4096
Ldump_debug_final_dr_ok:
    lsl     x2, x2, #2
    CALL    write_file_raw

    mov     x0, sp
    LDG     x1, opt_dump_debug
    ADRG    x2, dbg_f_final_w
    CALL    join_path
    mov     x0, sp
    ldr     x1, [x19, #TRN_PARAMS]
    ldr     x2, [x19, #TRN_N_PARAMS]
    lsl     x2, x2, #2
    CALL    write_file_raw

    add     sp, sp, #512
    POP     x19
    RET

// ============================================================================
// LOGGING, FORMATTING & TINY SYSCALL UTILITIES
// ============================================================================

    .p2align 2
print_banner:
    PUSH    x19
    ADRG    x19, g_trn

    mov     w0, #1
    ADRG    x1, msg_hdr_1
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_LAYERS]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_hdr_d
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_DIM]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_hdr_h
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_HEADS]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_hdr_ff
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_HIDDEN]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_hdr_v
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_VOCAB]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_hdr_p
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_N_PARAMS]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_nl
    mov     w2, #1
    CALL    sys_write_all

    mov     w0, #1
    ADRG    x1, msg_hdr_2
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_BATCH]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_hdr_t
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_SEQ]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_hdr_steps
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_STEPS]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_hdr_thr
    CALL    write_cstr
    mov     w0, #1
    LDG     x1, opt_threads
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_hdr_tr
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_TRAIN_LEN]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_hdr_va
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_VAL_LEN]
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_nl
    mov     w2, #1
    CALL    sys_write_all

    POP     x19
    RET

// void print_step_line(uint64 step1, int has_val)
    .p2align 2
print_step_line:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    mov     x21, x0                     // step1
    mov     w22, w1                     // has_val
    ADRG    x19, g_trn

    mov     w0, #1
    ADRG    x1, msg_step
    CALL    write_cstr
    mov     w0, #1
    mov     x1, x21
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_slash
    CALL    write_cstr
    mov     w0, #1
    ldr     x1, [x19, #TRN_STEPS]
    CALL    write_u64

    mov     w0, #1
    ADRG    x1, msg_loss
    CALL    write_cstr
    ldr     s0, [x19, #TRN_LAST_LOSS]
    fcvt    d0, s0
    mov     w0, #1
    CALL    write_f64_4dp

    cbz     w22, Lprint_step_line_no_val
    mov     w0, #1
    ADRG    x1, msg_val
    CALL    write_cstr
    LDG     s0, val_loss_tmp
    fcvt    d0, s0
    mov     w0, #1
    CALL    write_f64_4dp
Lprint_step_line_no_val:

    mov     w0, #1
    ADRG    x1, msg_gnorm
    CALL    write_cstr
    ldr     s0, [x19, #TRN_LAST_GNORM]
    fcvt    d0, s0
    mov     w0, #1
    CALL    write_f64_2dp

    mov     w0, #1
    ADRG    x1, msg_lr
    CALL    write_cstr
    ldr     s0, [x19, #TRN_LAST_LR]
    fcvt    d0, s0
    mov     w0, #1
    CALL    write_f64_6dp

    // Step time (ms) and tok/s
    LDG     x9, tm_step_end
    LDG     x12, tm_step_start
    sub     x9, x9, x12
    cbnz    x9, Lprint_step_line_st_ok
    mov     x9, #1
Lprint_step_line_st_ok:
    scvtf   d0, x9
    STG     d0, tm_tmp

    mov     w0, #1
    ADRG    x1, msg_ms_sep
    CALL    write_cstr
    LDG     d0, tm_tmp
    LDG     d1, md_1e6
    fdiv    d0, d0, d1
    mov     w0, #1
    CALL    write_f64_2dp
    mov     w0, #1
    ADRG    x1, msg_ms_tps
    CALL    write_cstr
    ldr     w12, [x19, #TRN_BT]         // 32-bit signed read (VEX.W0), as in x86
    scvtf   d0, w12
    LDG     d1, md_1e9
    fmul    d0, d0, d1
    LDG     d1, tm_tmp
    fdiv    d0, d0, d1
    mov     w0, #1
    CALL    write_f64_2dp
    mov     w0, #1
    ADRG    x1, msg_tps_nl
    CALL    write_cstr

    POP     x22
    POP     x21
    POP     x19
    RET

// void print_sample_block(uint64 step_num)
    .p2align 2
print_sample_block:
    PUSH    x19
    sub     sp, sp, #16
    mov     x19, x0
    // Fixed seed per sample block so evolution is clean & reproducible
    MOVQ    x9, 0x9E3779B97F4A7C15
    eor     x9, x9, x19
    orr     x9, x9, #1
    str     x9, [sp, #0]

    LDG     x12, tui_active
    cbz     x12, Lprint_sample_block_plain_sample

    // TUI mode: capture sample into TUI Live Sample buffer & re-render!
    mov     x0, x19
    CALL    tui_sample_begin
    LDG     x0, opt_prompt
    LDG     x1, opt_sample_tokens
    LDG     s0, opt_temp
    LDG     s1, opt_topp
    mov     x2, sp
    CALL    gpt_sample
    CALL    tui_sample_end
    CALL    tui_render
    b       Lprint_sample_block_done

Lprint_sample_block_plain_sample:
    mov     w0, #1
    ADRG    x1, msg_samp_hdr
    CALL    write_cstr
    mov     w0, #1
    mov     x1, x19
    CALL    write_u64
    mov     w0, #1
    ADRG    x1, msg_samp_hdr2
    CALL    write_cstr

    LDG     x0, opt_prompt
    LDG     x1, opt_sample_tokens
    LDG     s0, opt_temp
    LDG     s1, opt_topp
    mov     x2, sp
    CALL    gpt_sample

    mov     w0, #1
    ADRG    x1, msg_samp_end
    CALL    write_cstr

Lprint_sample_block_done:
    add     sp, sp, #16
    POP     x19
    RET

// int64 sys_mkdir(const char *path)
// DEVIATION: the x86 issued the raw Linux mkdir syscall (SYS_mkdir = 83);
// here it is libSystem mkdir(path, 0755) through SYS (result / -errno in x9).
    .p2align 2
sys_mkdir:
    mov     w1, #0x1ed                  // 0o755
    SYS     mkdir
    RET

// void write_file_raw(const char *path, const void *buf, uint64 len)
    .p2align 2
write_file_raw:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    mov     x21, x1
    mov     x22, x2
    CALL    sys_openat_wr
    cmp     x9, #0
    b.lt    Lwrite_file_raw_done
    mov     x19, x9
    mov     w0, w19
    mov     x1, x21
    mov     x2, x22
    CALL    sys_write_all
    mov     x0, x19
    CALL    sys_close
Lwrite_file_raw_done:
    POP     x22
    POP     x21
    POP     x19
    RET

// void join_path(char *out, const char *dir, const char *file)
    .p2align 2
join_path:
Ljoin_path_cp_d:
    ldrb    w9, [x1]
    cbz     w9, Ljoin_path_sep
    strb    w9, [x0]
    add     x0, x0, #1
    add     x1, x1, #1
    b       Ljoin_path_cp_d
Ljoin_path_sep:
    mov     w12, #'/'
    strb    w12, [x0]
    add     x0, x0, #1
Ljoin_path_cp_f:
    ldrb    w9, [x2]
    strb    w9, [x0]
    add     x0, x0, #1
    add     x2, x2, #1
    cbnz    w9, Ljoin_path_cp_f
    RET

// float parse_f32_sci(const char *s) -> s0
// Supports optional '-', integer, optional '.frac', optional 'e'/'E'[+-]exp.
    .p2align 2
parse_f32_sci:
    movi    v0.2d, #0
    LDG     d1, md_ten
    mov     w3, #0                      // neg flag
    ldrb    w12, [x0]
    cmp     w12, #'-'
    b.ne    Lparse_f32_sci_int_lp
    mov     w3, #1
    add     x0, x0, #1
Lparse_f32_sci_int_lp:
    ldrb    w9, [x0]
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    Lparse_f32_sci_chk_dot
    fmul    d0, d0, d1
    scvtf   d2, w9
    fadd    d0, d0, d2
    add     x0, x0, #1
    b       Lparse_f32_sci_int_lp
Lparse_f32_sci_chk_dot:
    ldrb    w12, [x0]
    cmp     w12, #'.'
    b.ne    Lparse_f32_sci_chk_exp
    add     x0, x0, #1
    LDG     d3, md_tenth
Lparse_f32_sci_frac_lp:
    ldrb    w9, [x0]
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    Lparse_f32_sci_chk_exp
    scvtf   d2, w9
    fmul    d2, d2, d3
    fadd    d0, d0, d2
    LDG     d5, md_tenth
    fmul    d3, d3, d5
    add     x0, x0, #1
    b       Lparse_f32_sci_frac_lp
Lparse_f32_sci_chk_exp:
    ldrb    w9, [x0]
    cmp     w9, #'e'
    b.eq    Lparse_f32_sci_do_exp
    cmp     w9, #'E'
    b.ne    Lparse_f32_sci_apply_sign
Lparse_f32_sci_do_exp:
    add     x0, x0, #1
    mov     w4, #0                      // exp_neg = 0
    ldrb    w12, [x0]
    cmp     w12, #'-'
    b.ne    Lparse_f32_sci_chk_plus
    mov     w4, #1
    add     x0, x0, #1
    b       Lparse_f32_sci_exp_num
Lparse_f32_sci_chk_plus:
    ldrb    w12, [x0]
    cmp     w12, #'+'
    b.ne    Lparse_f32_sci_exp_num
    add     x0, x0, #1
Lparse_f32_sci_exp_num:
    mov     w5, #0
Lparse_f32_sci_exp_lp:
    ldrb    w9, [x0]
    sub     w9, w9, #'0'
    cmp     w9, #9
    b.hi    Lparse_f32_sci_exp_apply
    mov     w12, #10
    mul     w5, w5, w12
    add     w5, w5, w9
    add     x0, x0, #1
    b       Lparse_f32_sci_exp_lp
Lparse_f32_sci_exp_apply:
    cbz     w5, Lparse_f32_sci_apply_sign
    LDG     d4, md_ten
    cbz     w4, Lparse_f32_sci_exp_mul
    LDG     d4, md_tenth
Lparse_f32_sci_exp_mul:
    fmul    d0, d0, d4
    subs    w5, w5, #1
    b.ne    Lparse_f32_sci_exp_mul
Lparse_f32_sci_apply_sign:
    cbz     w3, Lparse_f32_sci_to_f32
    fneg    d0, d0                      // == vxorpd with md_signbit
Lparse_f32_sci_to_f32:
    fcvt    s0, d0
    RET

// void write_f64_4dp(int fd, double val)
    .p2align 2
write_f64_4dp:
    mov     x1, #10000
    mov     w2, #4
    b       write_f64_ndp

// void write_f64_6dp(int fd, double val)
write_f64_6dp:
    MOVI    w1, 1000000                 // zero-extends into x1
    mov     w2, #6
    // fallthrough

// void write_f64_ndp(int fd, uint64 scale, uint32 digits, double val)
write_f64_ndp:
    PUSH    x19
    PUSH    x21
    PUSH    x22
    PUSH    x23
    sub     sp, sp, #32
    mov     w19, w0                     // fd
    mov     x21, x1                     // scale (10^digits)
    mov     w22, w2                     // digits

    scvtf   d1, x21
    fmul    d0, d0, d1
    LDG     d1, md_half
    fadd    d0, d0, d1
    fcvtzs  x9, d0
    // x86 cvttsd2si returns INT64_MIN (negative -> clamped to 0 below) on
    // overflow; fcvtzs saturates to INT64_MAX instead, so map that to 0 too.
    MOVQ    x12, 0x7FFFFFFFFFFFFFFF
    cmp     x9, x12
    b.ne    Lwrite_f64_ndp_nosat
    mov     x9, #0
Lwrite_f64_ndp_nosat:
    cmp     x9, #0
    b.ge    Lwrite_f64_ndp_pos
    mov     w9, #0
Lwrite_f64_ndp_pos:
    udiv    x12, x9, x21
    msub    x2, x12, x21, x9            // rax = int, rdx = frac
    mov     x9, x12
    mov     x23, x2
    mov     w0, w19
    mov     x1, x9
    CALL    write_u64

    mov     w12, #'.'
    strb    w12, [sp]
    mov     x9, x23
    mov     w3, w22
    mov     x4, #10
Lwrite_f64_ndp_dig_lp:
    udiv    x12, x9, x4
    msub    x2, x12, x4, x9
    mov     x9, x12
    add     w2, w2, #'0'
    strb    w2, [sp, x3]
    subs    w3, w3, #1
    b.ne    Lwrite_f64_ndp_dig_lp

    mov     w0, w19
    mov     x1, sp
    add     w2, w22, #1
    CALL    sys_write_all

    add     sp, sp, #32
    POP     x23
    POP     x22
    POP     x21
    POP     x19
    RET

// ============================================================================
// RODATA & BSS
// ============================================================================
    .section __TEXT,__const
    .p2align 4
md_ten:     .double 10.0
md_tenth:   .double 0.1
md_half:    .double 0.5
md_1e6:     .double 1000000.0
md_1e9:     .double 1000000000.0
md_signbit: .quad 0x8000000000000000, 0

flg_data:          .asciz "--data"
flg_steps:         .asciz "--steps"
flg_batch:         .asciz "--batch"
flg_seq:           .asciz "--seq"
flg_dim:           .asciz "--dim"
flg_layers:        .asciz "--layers"
flg_heads:         .asciz "--heads"
flg_hidden:        .asciz "--hidden"
flg_lr:            .asciz "--lr"
flg_wd:            .asciz "--wd"
flg_grad_clip:     .asciz "--grad-clip"
flg_warmup:        .asciz "--warmup"
flg_seed:          .asciz "--seed"
flg_t:             .asciz "-t"
flg_eval_every:    .asciz "--eval-every"
flg_eval_batches:  .asciz "--eval-batches"
flg_log_every:     .asciz "--log-every"
flg_sample_every:  .asciz "--sample-every"
flg_sample_tokens: .asciz "--sample-tokens"
flg_temp:          .asciz "--temp"
flg_topp:          .asciz "--topp"
flg_save:          .asciz "--save"
flg_load:          .asciz "--load"
flg_sample_only:   .asciz "--sample-only"
flg_tui:           .asciz "--tui"
flg_plain:         .asciz "--plain"
flg_prompt:        .asciz "--prompt"
flg_dump_debug:    .asciz "--dump-debug"
flg_h:             .asciz "-h"
flg_help:          .asciz "--help"

def_prompt:        .byte 10, 0
dbg_f_meta:        .asciz "meta.bin"
dbg_f_init_w:      .asciz "init_weights.bin"
dbg_f_bx:          .asciz "batch_x.bin"
dbg_f_by:          .asciz "batch_y.bin"
dbg_f_g0:          .asciz "step0_grads.bin"
dbg_f_losses:      .asciz "losses.bin"
dbg_f_lrs:         .asciz "lrs.bin"
dbg_f_final_w:     .asciz "final_weights.bin"

msg_nl:            .byte 10
msg_hdr_1:         .asciz "[asm-gpt-train] Pure AArch64 Mini-GPT (FP32 NEON, libSystem only) | L="   // DEVIATION: port banner
msg_hdr_d:         .asciz " D="
msg_hdr_h:         .asciz " H="
msg_hdr_ff:        .asciz " FF="
msg_hdr_v:         .asciz " V="
msg_hdr_p:         .asciz " params="
msg_hdr_2:         .asciz "[asm-gpt-train] B="
msg_hdr_t:         .asciz " T="
msg_hdr_steps:     .asciz " steps="
msg_hdr_thr:       .asciz " threads="
msg_hdr_tr:        .asciz " train_tok="
msg_hdr_va:        .asciz " val_tok="
msg_init_val:      .asciz "[asm-gpt-train] step 0 (init) | val_loss="
msg_step:          .asciz "step "
msg_slash:         .asciz "/"
msg_loss:          .asciz " | train_loss="
msg_val:           .asciz " | val_loss="
msg_gnorm:         .asciz " | gnorm="
msg_lr:            .asciz " | lr="
msg_ms_sep:        .asciz " | "
msg_ms_tps:        .asciz " ms ("
msg_tps_nl:        .asciz " tok/s)\n"
msg_samp_hdr:      .asciz "--- sample @ step "
msg_samp_hdr2:     .asciz " ---\n"
msg_samp_end:      .asciz "\n--- end sample ---\n"
msg_saved:         .asciz "[asm-gpt-train] saved checkpoint: "
msg_done_1:        .asciz "[asm-gpt-train] done: "
msg_done_2:        .asciz " steps in "
msg_done_3:        .asciz " s ("
msg_done_4:        .asciz " ms/step, "
msg_done_5:        .asciz " train tok/s, threads="
msg_close_nl:      .asciz ")\n"

msg_err_need_load: .asciz "error: --sample-only requires --load <ckpt>\n"
msg_err_data:      .asciz "error: failed to load dataset\n"
msg_err_data_short: .asciz "error: dataset too short for --seq (the train and val splits need seq + 1 bytes each)\n"
msg_err_ckpt:      .asciz "error: failed to load checkpoint\n"
msg_err_save:      .asciz "error: failed to save checkpoint\n"
msg_err_oom:       .asciz "error: mmap arena allocation failed\n"
msg_err_shape:     .asciz "error: --dim, --hidden and head_dim must be multiples of 16, and --heads must divide --dim\n"
msg_err_dump_path: .asciz "error: --dump-debug path is longer than 493 bytes\n"

// NASM "..." / '...' strings do not process escapes: the two "\n" below are a
// literal backslash + 'n' in the original and are written as \\n here.
msg_usage:
    .ascii "asm-gpt-train (100% pure AArch64 NEON Mini-GPT trainer & sampler, libSystem only)\n"   // DEVIATION: port banner
    .ascii "Usage: asm-gpt-train --data <file> [options]\n"
    .ascii "       asm-gpt-train --load <ckpt> --sample-only --prompt \"ROMEO:\\n\" [options]\n"
    .ascii "  --data <path>         Dataset text file (auto 90%/10% train/val split)\n"
    .ascii "  --steps <N>           Training steps (default: 1500)\n"
    .ascii "  --batch <B>           Batch size (default: 16)\n"
    .ascii "  --seq <T>             Sequence length (default: 128)\n"
    .ascii "  --dim <D>             Model dimension, mult of 16 (default: 192)\n"
    .ascii "  --layers <L>          Transformer layers (default: 6)\n"
    .ascii "  --heads <H>           Attention heads, head_dim mult of 16 (default: 6)\n"
    .ascii "  --hidden <FF>         SwiGLU hidden dim, mult of 16 (default: 512)\n"
    .ascii "  --lr <float>          Peak learning rate (default: 0.001)\n"
    .ascii "  --wd <float>          AdamW weight decay on 2D weights (default: 0.1)\n"
    .ascii "  --grad-clip <float>   Global L2 gradient clip (default: 1.0)\n"
    .ascii "  --warmup <N>          Warmup steps (default: min(100, steps/10))\n"
    .ascii "  --seed <uint>         PRNG seed (default: 42)\n"
    .ascii "  -t <threads>          CPU thread count (default: auto)\n"
    .ascii "  --eval-every <K>      Val loss eval interval (default: 100)\n"
    .ascii "  --eval-batches <K>    Val eval batch count (default: 20)\n"
    .ascii "  --log-every <K>       Step log interval (default: 50)\n"
    .ascii "  --sample-every <K>    Live sample interval (default: 250)\n"
    .ascii "  --sample-tokens <M>   Generated chars per sample (default: 200)\n"
    .ascii "  --temp <float>        Sampling temperature, 0=greedy (default: 0.8)\n"
    .ascii "  --topp <float>        Top-p threshold (default: 0.95)\n"
    .ascii "  --save <path>         Save binary checkpoint (.gptckpt)\n"
    .ascii "  --load <path>         Load binary checkpoint (.gptckpt)\n"
    .ascii "  --sample-only         Generate from loaded checkpoint without training\n"
    .ascii "  --prompt <str>        Sampling prompt (supports \\n escapes)\n"
    .ascii "  --tui                 Force live ANSI/UTF-8 TUI dashboard (auto on TTY)\n"
    .ascii "  --plain               Force plain line-by-line log output (auto on pipe)\n"
    .ascii "  --dump-debug <dir>    Dump weights/batch/grads/losses for PyTorch verify\n"
    .byte 0

// ---- .bss ----
BSS opt_data,          8, 3
BSS opt_save,          8, 3
BSS opt_load,          8, 3
BSS opt_dump_debug,    8, 3
BSS opt_prompt,        8, 3
BSS opt_threads,       8, 3
BSS opt_eval_every,    8, 3
BSS opt_eval_batches,  8, 3
BSS opt_log_every,     8, 3
BSS opt_sample_every,  8, 3
BSS opt_sample_tokens, 8, 3
BSS opt_seed,          8, 3
BSS opt_tui_mode,      8, 3
BSS tui_active,        8, 3
BSS opt_temp,          4, 2
BSS opt_topp,          4, 2
BSS cur_lr,            4, 2
BSS val_loss_tmp,      4, 2
BSS tm_train_start,    8, 3
BSS tm_train_end,      8, 3
BSS tm_step_start,     8, 3
BSS tm_step_end,       8, 3
BSS tm_tmp,            8, 3

BSS dbg_losses,        16384, 6
BSS dbg_lrs,           16384, 6
