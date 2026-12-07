// ============================================================================
// main.S — llm-asm CLI for macOS arm64 (port of 01-qwen3-inference/main.asm:
// same flags and stderr protocol, so `scripts/verify_ref.py --compare-asm`
// drives it unchanged):
//   llm-asm -m model.asmbin [-p prompt] [-n max_new] [-t threads] [-c ctx]
//           [--think] [--raw] [--chat] [--exact] [--dump-logits file] [--print-tokens]
//           [--temp f] [--topp f] [--seed n] [--no-batch] [--write-asmbin file]
// -m also takes an official Qwen3 Q8_0 GGUF (converted in memory by gguf.S).
// stdout: generated text.  stderr: timings, PROMPT_TOKENS:/GEN_TOKENS: lines.
// --dump-logits: the prefill (first generated token) logits, vocab x f32.
// Greedy (argmax) when --temp <= 0 (default), else temperature + top-p sampling
// (shared/math.asm sample_top_p, xorshift64* seeded by --seed; same defaults as
// 01: temp 0, topp 0.95, seed 42). Stops on either EOS id, -n tokens or a full context.
// --chat: multi-turn REPL on stdin; the KV cache carries over between turns
// (assistant turns are closed with <|im_end|>\n, as in the x86 engine).
// Commands: /clear /new /reset, /think /nothink, /quit /exit exit.
// ============================================================================

#include "engine.h"

#define MAX_TOKENS 65536
#define LINE_MAX   4096

// g_opt fields
#define O_MODEL   0
#define O_PROMPT  8
#define O_MAXNEW  16
#define O_THREADS 24
#define O_CTX     32
#define O_THINK   40
#define O_RAW     48
#define O_DUMP    56
#define O_PTOKS   64
#define O_T0      72
#define O_T1      80
#define O_T2      88
#define O_CHAT    96
#define O_POS     104   // chat position (KV length kept between turns)
#define O_DUMPH   112   // --dump-hidden: final normed hidden state after prefill (dim f32)
#define O_TEMP    120   // f32 --temp (0 = greedy)
#define O_TOPP    128   // f32 --topp
#define O_RNG     136   // u64 xorshift64* state (--seed, never 0)
#define O_NOBATCH 144   // --no-batch: CPU prefill token by token
#define O_ENGINE  160   // --model ID: Engine ABI v1 on stdin/stdout (asm-llm-server --engine; serve.S)
#define O_SAVE    152   // --write-asmbin: write the loaded model image (GGUF -> .asmbin v2) and exit
#define PROBS_MAX 262144 // sampling scratch (floats), >= vocab

    .text

// Lput_ids(fd, label, ids, n): "label" + comma-separated ids + "\n"
Lput_ids:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x2
    mov     x21, x3
    bl      _put_str
    mov     x22, #0
1:  cmp     x22, x21
    b.hs    3f
    cbz     x22, 2f
    mov     x0, x19
    ADDR    x1, s_comma
    bl      _put_str
2:  ldr     w1, [x20, x22, lsl #2]
    mov     x0, x19
    bl      _put_u64
    add     x22, x22, #1
    b       1b
3:  mov     x0, x19
    ADDR    x1, s_nl
    bl      _put_str
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// Lput_rate(label, ntok, ns): "label N tok in X ms (Y tok/s)\n" on stderr
Lput_rate:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     d8, [sp, #32]
    mov     x19, x1
    mov     x20, x2
    mov     x1, x0
    mov     x0, #2
    bl      _put_str
    mov     x0, #2
    mov     x1, x19
    bl      _put_u64
    mov     x0, #2
    ADDR    x1, s_in
    bl      _put_str
    ucvtf   d8, x20
    mov     x9, #16960
    movk    x9, #15, lsl #16            // 1e6
    ucvtf   d1, x9
    fdiv    d0, d8, d1                  // ms
    mov     x0, #2
    bl      _put_f2
    mov     x0, #2
    ADDR    x1, s_ms
    bl      _put_str
    ucvtf   d0, x19
    mov     x9, #0xCA00
    movk    x9, #0x3B9A, lsl #16        // 1e9
    ucvtf   d1, x9
    fmul    d0, d0, d1
    fmov    d1, #1.0
    fmax    d8, d8, d1
    fdiv    d0, d0, d8                  // tok/s
    mov     x0, #2
    bl      _put_f2
    mov     x0, #2
    ADDR    x1, s_tps
    bl      _put_str
    ldr     d8, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// Lfwd(tok, pos, want): transformer_forward
.macro FWD tok, pos, want
    mov     x0, \tok
    mov     x1, \pos
    mov     x2, #\want
    bl      _transformer_forward
.endm

// ----------------------------------------------------------------------------
// Lpick(logits x0, vocab x1) -> x0 next token: argmax when temp <= 0, else
// _sample_top_p(logits, g_probs, vocab, temp, topp, &rng). Keeps x19-x28.
Lpick:
    ADDR    x9, g_opt
    ldr     s0, [x9, #O_TEMP]
    fcmp    s0, #0.0
    b.gt    1f
    b       _argmax_f32
1:  ldr     s1, [x9, #O_TOPP]
    add     x3, x9, #O_RNG
    mov     x2, x1
    ADDR    x1, g_probs
    b       _sample_top_p

// _prefill_ids(ids x0, n x1, pos x2): KV cache for ids[0..n) at positions
// pos.., logits of the last one. --gpu batched; CPU batches of CPU_PB in the
// default Q8 mode; per token otherwise (--exact, --dump-layers, --no-batch, Q4,
// Qwen3.5: its DeltaNet layers are recurrent).
FUNC(prefill_ids)
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x24, x25, [sp, #32]
    stp     x26, x28, [sp, #48]
    mov     x24, x0
    mov     x25, x1
    mov     x19, x2
    ADDR    x28, g_opt
    GM      x9
    ldr     x9, [x9, #M_ARCH35]
    cbnz    x9, 33f
    // --gpu: batched prefill (not with --dump-layers, which needs per-token x)
    cmp     x25, #1
    b.ls    31f
    ADDR    x9, _g_use_gpu
    ldr     x9, [x9]
    cbz     x9, 31f
    ADDR    x9, _g_dump_layers_fd
    ldr     x9, [x9]
    cbnz    x9, 31f
    mov     x0, x24
    mov     x1, x25
    mov     x2, x19
    bl      _gpu_prefill
    b       32f
31: // CPU batched prefill (default Q8 mode): chunks of CPU_PB tokens, bit-identical
    // to the per-token loop below (not --exact, --dump-layers, --no-batch, Q4)
    cmp     x25, #1
    b.ls    33f
    ldr     x9, [x28, #O_NOBATCH]
    cbnz    x9, 33f
    ADDR    x9, _g_exact
    ldr     w9, [x9]
    cbnz    w9, 33f
    ADDR    x9, _g_dump_layers_fd
    ldr     x9, [x9]
    cbnz    x9, 33f
    GM      x9                          // Q4 model: per-token (batch kernel is Q8_0 only)
    ldr     x10, [x9, #M_Q4G]
    ldr     x11, [x9, #M_Q4E]
    orr     x10, x10, x11
    cbnz    x10, 33f
    mov     x26, #0                     // tokens done
34: sub     x2, x25, x26
    mov     x9, #CPU_PB
    cmp     x2, x9
    csel    x2, x9, x2, hi              // chunk = min(left, CPU_PB)
    add     x0, x24, x26, lsl #2
    add     x1, x19, x26
    add     x26, x26, x2
    cmp     x26, x25
    cset    x3, eq                      // logits for the last chunk only
    bl      _transformer_forward_batch
    cmp     x26, x25
    b.lo    34b
    b       32f
33: mov     x26, #0
3:  ldr     w0, [x24, x26, lsl #2]
    add     x1, x19, x26
    sub     x9, x25, #1
    cmp     x26, x9
    cset    x2, eq                      // logits only for the last prompt token
    bl      _transformer_forward
    add     x26, x26, #1
    cmp     x26, x25
    b.lo    3b
32: ldp     x26, x28, [sp, #48]
    ldp     x24, x25, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

// _pick_temp(logits x0, vocab x1, temp s0): Lpick at this temperature
// (--engine: per request; top-p and the PRNG state stay those of the CLI)
FUNC(pick_temp)
    ADDR    x9, g_opt
    str     s0, [x9, #O_TEMP]
    b       Lpick

// Lrun_turn(n_prompt): prefill g_ids[0..n) from g_opt.pos, greedy decode,
// stats. Chat mode: close the turn with <|im_end|>\n and keep the position.
// ----------------------------------------------------------------------------
Lrun_turn:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ADDR    x28, g_opt
    GM      x27
    mov     x25, x0                     // n_prompt
    ldr     x19, [x28, #O_POS]          // start position
    ldr     x20, [x27, #M_CTX]
    // chat: reset when the turn (+64 tokens of room) does not fit
    cbz     x19, 1f
    add     x9, x19, x25
    add     x9, x9, #64
    cmp     x9, x20
    b.lo    1f
    mov     x19, #0
    mov     x0, #2
    ADDR    x1, s_ctx_full
    bl      _put_str
1:  add     x9, x19, x25
    cmp     x9, x20
    b.hs    Lturn_too_long
    ldr     x9, [x28, #O_PTOKS]
    cbz     x9, 2f
    mov     x0, #2
    ADDR    x1, s_ptoks
    ADDR    x2, g_ids
    mov     x3, x25
    bl      Lput_ids
2:  // ---- prefill ----
    bl      _now_ns
    str     x0, [x28, #O_T0]
    ADDR    x24, g_ids
    mov     x0, x24
    mov     x1, x25
    mov     x2, x19
    bl      _prefill_ids
32: add     x19, x19, x25               // pos = next free position
    bl      _now_ns
    str     x0, [x28, #O_T1]
    ldr     x0, [x28, #O_DUMP]
    cbz     x0, 4f
    sub     sp, sp, #16
    mov     x9, #420                    // 0644, variadic: on the stack (Darwin arm64)
    str     x9, [sp]
    mov     x1, #0x601                  // O_WRONLY | O_CREAT | O_TRUNC
    bl      _open
    add     sp, sp, #16
    tbnz    w0, #31, 4f
    mov     x23, x0
    ldr     x1, [x27, #M_LOGITS]
    ldr     x2, [x27, #M_VOCAB]
    lsl     x2, x2, #2
    bl      _write
    mov     x0, x23
    bl      _close
4:  ldr     x0, [x28, #O_DUMPH]
    cbz     x0, 41f
    sub     sp, sp, #16
    mov     x9, #420
    str     x9, [sp]
    mov     x1, #0x601
    bl      _open
    add     sp, sp, #16
    tbnz    w0, #31, 41f
    mov     x23, x0
    ldr     x1, [x27, #M_X]
    ldr     x2, [x27, #M_DIM]
    lsl     x2, x2, #2
    bl      _write
    mov     x0, x23
    bl      _close
41: // ---- decode (greedy or sampled) ----
    ldr     x0, [x27, #M_LOGITS]
    ldr     x1, [x27, #M_NPICK]
    bl      Lpick
    mov     x23, x0                     // next token
    ADDR    x24, g_gen
    mov     x26, #0                     // generated
    mov     x21, #0                     // 1 = last token not yet fed
    ldr     x22, [x28, #O_MAXNEW]
    // --gpu (not --dump-layers): pipelined. While the GPU runs the token at
    // pos, the CPU already encodes and commits pos + 1, whose input token is
    // the GPU's own argmax of pos (M_TOKS slots); the CPU only waits for pos.
    // (greedy only: sampling needs the logits on the CPU for every token)
    ADDR    x9, _g_use_gpu
    ldr     x9, [x9]
    cbz     x9, 5f
    ADDR    x9, _g_dump_layers_fd
    ldr     x9, [x9]
    cbnz    x9, 5f
    ldr     s0, [x28, #O_TEMP]
    fcmp    s0, #0.0
    b.gt    5f
    ADDR    x9, g_inflight
    str     xzr, [x9]
50: cmp     x26, x22
    b.hs    59f
    ldr     x9, [x27, #M_EOS1]
    cmp     x23, x9
    b.eq    59f
    ldr     x9, [x27, #M_EOS2]
    cmp     x23, x9
    b.eq    59f
    str     w23, [x24, x26, lsl #2]
    add     x26, x26, #1
    mov     x0, #1
    mov     x1, x23
    bl      _tok_write
    mov     x21, #1
    cmp     x26, x22
    b.hs    59f
    cmp     x19, x20
    b.hs    59f
    // the command buffer feeding x23 at x19: already in flight, or start it
    ADDR    x9, g_inflight
    ldr     x10, [x9]
    cbnz    x10, 51f
    ldr     x9, [x27, #M_TOKS]
    and     x10, x19, #3
    str     w23, [x9, x10, lsl #2]
    mov     x0, x19
    bl      _gpu_forward_async
    ADDR    x9, g_inflight
    str     x0, [x9]
51: // start pos + 1 now if its token (the argmax of pos) will be fed:
    // generated + 1 < max_new and pos + 1 < ctx (same rule as the loop below)
    mov     x0, #0
    add     x9, x26, #1
    cmp     x9, x22
    b.hs    52f
    add     x9, x19, #1
    cmp     x9, x20
    b.hs    52f
    add     x0, x19, #1
    bl      _gpu_forward_async
52: ADDR    x9, g_inflight
    ldr     x10, [x9]
    str     x0, [x9]                    // in flight: pos + 1 (or none)
    mov     x0, x10
    bl      _gpu_wait                   // pos done: its argmax is in the slot
    cbnz    x0, 58f
    add     x19, x19, #1
    mov     x21, #0
    ldr     x9, [x27, #M_TOKS]
    and     x10, x19, #3
    ldr     w23, [x9, x10, lsl #2]
    b       50b
59: bl      _now_ns                     // stats end before the drain
    str     x0, [x28, #O_T2]
    ADDR    x9, g_inflight              // speculative pos + 1 (EOS): discard
    ldr     x0, [x9]
    cbz     x0, 71f
    str     xzr, [x9]
    bl      _gpu_wait
    cbz     x0, 71f
58: mov     w0, #1
    bl      _exit
5:  cmp     x26, x22
    b.hs    7f
    ldr     x9, [x27, #M_EOS1]
    cmp     x23, x9
    b.eq    7f
    ldr     x9, [x27, #M_EOS2]
    cmp     x23, x9
    b.eq    7f
    str     w23, [x24, x26, lsl #2]
    add     x26, x26, #1
    mov     x0, #1
    mov     x1, x23
    bl      _tok_write
    mov     x21, #1
    cmp     x26, x22
    b.hs    7f
    cmp     x19, x20
    b.hs    7f
    FWD     x23, x19, 1
    add     x19, x19, #1
    mov     x21, #0
    ldr     x0, [x27, #M_LOGITS]
    ldr     x1, [x27, #M_NPICK]
    bl      Lpick
    mov     x23, x0
    b       5b
7:  bl      _now_ns
    str     x0, [x28, #O_T2]
71:
    mov     x0, #1
    ADDR    x1, s_nl
    bl      _put_str
    // ---- chat: close the assistant turn in the KV cache ----
    ldr     x9, [x28, #O_CHAT]
    cbz     x9, 9f
    cbz     x21, 8f
    cmp     x19, x20
    b.hs    8f
    FWD     x23, x19, 0                 // feed the last generated token
    add     x19, x19, #1
8:  ldr     x9, [x28, #O_RAW]
    cbnz    x9, 81f
    add     x9, x19, #2
    cmp     x9, x20
    b.hs    81f
    ldr     x9, [x27, #M_T_IME]
    FWD     x9, x19, 0
    add     x19, x19, #1
    ldr     x9, [x27, #M_T_NL]
    FWD     x9, x19, 0
    add     x19, x19, #1
81: str     x19, [x28, #O_POS]
9:  // ---- stats ----
    ldr     x9, [x28, #O_PTOKS]
    cbz     x9, 10f
    mov     x0, #2
    ADDR    x1, s_gtoks
    mov     x2, x24
    mov     x3, x26
    bl      Lput_ids
10: ADDR    x0, s_prefill
    mov     x1, x25
    ldr     x9, [x28, #O_T0]
    ldr     x2, [x28, #O_T1]
    sub     x2, x2, x9
    bl      Lput_rate
    ADDR    x0, s_decode
    mov     x1, x26
    ldr     x9, [x28, #O_T1]
    ldr     x2, [x28, #O_T2]
    sub     x2, x2, x9
    bl      Lput_rate
    ADDR    x9, _g_use_gpu              // --gpu: GPU execution time vs wall time
    ldr     x9, [x9]
    cbz     x9, 11f
    mov     x0, #2
    ADDR    x1, s_gpubusy
    bl      _put_str
    bl      _gpu_busy_ms
    mov     x0, #2
    bl      _put_f2
    mov     x0, #2
    ADDR    x1, s_gpubusy2
    bl      _put_str
    ldr     x9, [x28, #O_T0]
    ldr     x10, [x28, #O_T2]
    sub     x9, x10, x9
    ucvtf   d0, x9
    mov     x10, #16960
    movk    x10, #15, lsl #16           // 1e6
    ucvtf   d1, x10
    fdiv    d0, d0, d1
    mov     x0, #2
    bl      _put_f2
    mov     x0, #2
    ADDR    x1, s_gpubusy3
    bl      _put_str
11: mov     x0, #0
    b       Lturn_ret
Lturn_too_long:
    mov     x0, #2
    ADDR    x1, s_err_ctx
    bl      _put_str
    mov     x0, #1
Lturn_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// Ltokenize(cstr) -> n tokens in g_ids (chat template unless --raw)
Ltokenize:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x0
    bl      _str_len
    mov     x1, x0
    mov     x2, #(MAX_TOKENS - 16)
    cmp     x1, x2
    csel    x1, x2, x1, hi              // bound the byte count by the id buffer
    mov     x0, x19
    ADDR    x20, g_opt
    ldr     x9, [x20, #O_RAW]
    cbz     x9, 1f
    ADDR    x2, g_ids
    bl      _tok_encode
    b       2f
1:  ldr     x2, [x20, #O_THINK]
    ADDR    x3, g_ids
    bl      _tok_chat_prompt
2:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// Lread_line(buf) -> length (without \n), -1 on EOF with nothing read
Lread_line:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    mov     x20, #0
1:  cmp     x20, #(LINE_MAX - 1)
    b.hs    3f
    mov     x0, #0
    add     x1, x19, x20
    mov     x2, #1
    bl      _read
    cmp     x0, #1
    b.ne    2f
    ldrb    w9, [x19, x20]
    cmp     w9, #10
    b.eq    3f
    add     x20, x20, #1
    b       1b
2:  cbnz    x20, 3f
    mov     x0, #-1
    b       4f
3:  strb    wzr, [x19, x20]
    mov     x0, x20
4:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

.macro FLAG str, target
    mov     x0, x22
    ADDR    x1, \str
    bl      _str_eq
    cbnz    x0, \target
.endm

.macro LINECMD str, target
    mov     x0, x23
    ADDR    x1, \str
    bl      _str_eq
    cbnz    x0, \target
.endm

// next argv value -> x0 (or usage error)
.macro NEXTARG
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    Lusage_err
    ldr     x0, [x20, x21, lsl #3]
.endm

    .globl _main
    .p2align 2
_main:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0                     // argc
    mov     x20, x1                     // argv
    ADDR    x28, g_opt

    mov     x21, #1
Larg:
    cmp     x21, x19
    b.hs    Largs_done
    ldr     x22, [x20, x21, lsl #3]
    FLAG    f_m, Lo_m
    FLAG    f_p, Lo_p
    FLAG    f_n, Lo_n
    FLAG    f_t, Lo_t
    FLAG    f_c, Lo_c
    FLAG    f_think, Lo_think
    FLAG    f_raw, Lo_raw
    FLAG    f_chat, Lo_chat
    FLAG    f_dump, Lo_dump
    FLAG    f_ptoks, Lo_ptoks
    FLAG    f_exact, Lo_exact
    FLAG    f_gpu, Lo_gpu
    FLAG    f_dumph, Lo_dumph
    FLAG    f_dumpl, Lo_dumpl
    FLAG    f_temp, Lo_temp
    FLAG    f_topp, Lo_topp
    FLAG    f_seed, Lo_seed
    FLAG    f_nobatch, Lo_nobatch
    FLAG    f_save, Lo_save
    FLAG    f_engine, Lo_engine
    FLAG    f_h, Lusage
    FLAG    f_help, Lusage
    b       Lusage_err
Lo_m:
    NEXTARG
    str     x0, [x28, #O_MODEL]
    b       Larg_next
Lo_p:
    NEXTARG
    str     x0, [x28, #O_PROMPT]
    b       Larg_next
Lo_n:
    NEXTARG
    bl      _parse_u64
    str     x0, [x28, #O_MAXNEW]
    b       Larg_next
Lo_t:
    NEXTARG
    bl      _parse_u64
    str     x0, [x28, #O_THREADS]
    b       Larg_next
Lo_c:
    NEXTARG
    bl      _parse_u64
    str     x0, [x28, #O_CTX]
    b       Larg_next
Lo_think:
    mov     x9, #1
    str     x9, [x28, #O_THINK]
    b       Larg_next
Lo_raw:
    mov     x9, #1
    str     x9, [x28, #O_RAW]
    b       Larg_next
Lo_chat:
    mov     x9, #1
    str     x9, [x28, #O_CHAT]
    b       Larg_next
Lo_dump:
    NEXTARG
    str     x0, [x28, #O_DUMP]
    b       Larg_next
Lo_ptoks:
    mov     x9, #1
    str     x9, [x28, #O_PTOKS]
    b       Larg_next
Lo_dumph:
    NEXTARG
    str     x0, [x28, #O_DUMPH]
    b       Larg_next
Lo_dumpl:
    NEXTARG
    sub     sp, sp, #16
    mov     x9, #420
    str     x9, [sp]
    mov     x1, #0x601
    bl      _open
    add     sp, sp, #16
    ADDR    x9, _g_dump_layers_fd
    str     x0, [x9]
    b       Larg_next
Lo_temp:
    NEXTARG
    bl      _parse_f32
    str     s0, [x28, #O_TEMP]
    b       Larg_next
Lo_topp:
    NEXTARG
    bl      _parse_f32
    str     s0, [x28, #O_TOPP]
    b       Larg_next
Lo_seed:
    NEXTARG
    bl      _parse_u64
    cmp     x0, #0
    csinc   x0, x0, xzr, ne             // xorshift64* state must be non-zero
    str     x0, [x28, #O_RNG]
    b       Larg_next
Lo_nobatch:
    mov     x9, #1
    str     x9, [x28, #O_NOBATCH]
    b       Larg_next
Lo_engine:
    NEXTARG
    str     x0, [x28, #O_ENGINE]
    b       Larg_next
Lo_save:
    NEXTARG
    str     x0, [x28, #O_SAVE]
    b       Larg_next
Lo_gpu:
    mov     x9, #1
    ADDR    x10, _g_use_gpu
    str     x9, [x10]
    b       Larg_next
Lo_exact:
    mov     w9, #1
    ADDR    x10, _g_exact
    str     w9, [x10]
Larg_next:
    add     x21, x21, #1
    b       Larg

Largs_done:
    ldr     x0, [x28, #O_MODEL]
    ldr     x9, [x28, #O_ENGINE]
    cmp     x0, #0
    csel    x0, x9, x0, eq              // --model ID without -m: ID is the file
    str     x0, [x28, #O_MODEL]
    cbz     x0, Lusage_err
    ADDR    x9, _g_use_gpu
    ldr     x9, [x9]
    cbz     x9, 1f
    bl      _gpu_init                   // before model_load: buffers get wrapped
    cbnz    x0, Lgpu_fail
1:  ldr     x0, [x28, #O_MODEL]
    ldr     x1, [x28, #O_CTX]
    bl      _model_load
    cbnz    x0, Lload_fail
    ldr     x0, [x28, #O_SAVE]
    cbnz    x0, Lsave
    GM      x9
    ldr     x9, [x9, #M_VOCAB]
    mov     x10, #PROBS_MAX
    cmp     x9, x10
    b.hi    Lvocab_big
    // Q4 (.asmbin v4): CPU in the default Q8-activation mode (as x86 FAST_Q8),
    // or --gpu (Q4 x FP32 on Metal); no CPU --exact kernel (x86 FAST_Q8=0 neither)
    GM      x9
    ldr     x10, [x9, #M_Q4G]
    ldr     x11, [x9, #M_Q4E]
    orr     x10, x10, x11
    cbz     x10, 1f
    ADDR    x9, _g_exact
    ldr     w9, [x9]
    cbnz    w9, Lq4_mode
1:  ADDR    x9, _g_use_gpu
    ldr     x9, [x9]
    cbz     x9, 2f
    GM      x10                         // Qwen3.5 (v3): CPU only for now
    ldr     x10, [x10, #M_ARCH35]
    cbz     x10, 3f
    mov     x0, #2
    ADDR    x1, s_err_gpu35
    bl      _put_str
    b       Lgpu_fail
3:  bl      _gpu_check
    cbz     x0, 2f
    mov     x0, #2
    ADDR    x1, s_err_gpushape
    bl      _put_str
    b       Lgpu_fail
2:
    ldr     x0, [x28, #O_THREADS]
    bl      _tp_init
    ldr     x9, [x28, #O_ENGINE]
    cbz     x9, 1f
    bl      _serve_abi                  // --model: asm-llm-server engine
    b       Lmain_ret
1:

    ldr     x9, [x28, #O_CHAT]
    cbnz    x9, Lchat

    // ---- single shot ----
    ldr     x0, [x28, #O_PROMPT]
    cbnz    x0, 1f
    ADDR    x0, s_def_prompt
1:  bl      Ltokenize
    cbz     x0, Lempty
    bl      Lrun_turn
    b       Lmain_ret

    // ---- interactive chat ----
Lchat:
    mov     x0, #2
    ADDR    x1, s_chat_help
    bl      _put_str
    ldr     x0, [x28, #O_PROMPT]
    cbz     x0, Lchat_loop
    bl      Ltokenize
    cbz     x0, Lchat_loop
    bl      Lrun_turn
Lchat_loop:
    mov     x0, #2
    ADDR    x1, s_chat_prompt
    bl      _put_str
    ADDR    x0, g_line
    bl      Lread_line
    tbnz    x0, #63, Lchat_eof
    // trim spaces / tabs at both ends
    ADDR    x23, g_line
1:  ldrb    w9, [x23]
    cmp     w9, #' '
    ccmp    w9, #9, #4, ne
    b.ne    2f
    add     x23, x23, #1
    b       1b
2:  mov     x0, x23
    bl      _str_len
    cbz     x0, Lchat_loop
    add     x9, x23, x0
3:  ldrb    w10, [x9, #-1]
    cmp     w10, #' '
    ccmp    w10, #9, #4, ne
    b.ne    4f
    strb    wzr, [x9, #-1]!
    cmp     x9, x23
    b.hi    3b
4:  ldrb    w9, [x23]
    cbz     w9, Lchat_loop
    LINECMD c_quit, Lchat_eof
    LINECMD c_exit_s, Lchat_eof
    LINECMD c_exit, Lchat_eof
    LINECMD c_clear, Lchat_clear
    LINECMD c_new, Lchat_clear
    LINECMD c_reset, Lchat_clear
    LINECMD c_think, Lchat_think
    LINECMD c_nothink, Lchat_nothink
    mov     x0, x23
    bl      Ltokenize
    cbz     x0, Lchat_loop
    bl      Lrun_turn
    b       Lchat_loop
Lchat_clear:
    str     xzr, [x28, #O_POS]
    mov     x0, #2
    ADDR    x1, s_cleared
    bl      _put_str
    GM      x9
    ldr     x1, [x9, #M_CTX]
    mov     x0, #2
    bl      _put_u64
    mov     x0, #2
    ADDR    x1, s_close_nl
    bl      _put_str
    b       Lchat_loop
Lchat_think:
    mov     x9, #1
    str     x9, [x28, #O_THINK]
    mov     x0, #2
    ADDR    x1, s_think_on
    bl      _put_str
    b       Lchat_loop
Lchat_nothink:
    str     xzr, [x28, #O_THINK]
    mov     x0, #2
    ADDR    x1, s_think_off
    bl      _put_str
    b       Lchat_loop
Lchat_eof:
    mov     w0, #0

Lmain_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

Lusage:
    mov     x0, #1
    ADDR    x1, s_usage
    bl      _put_str
    mov     w0, #0
    b       Lmain_ret
Lusage_err:
    mov     x0, #2
    ADDR    x1, s_usage
    bl      _put_str
    mov     w0, #1
    b       Lmain_ret
Lq4_mode:
    mov     x0, #2
    ADDR    x1, s_err_q4mode
    bl      _put_str
    mov     w0, #2
    b       Lmain_ret
Lvocab_big:
    mov     x0, #2
    ADDR    x1, s_err_vocab
    bl      _put_str
    mov     w0, #2
    b       Lmain_ret
// --write-asmbin FILE: the model image as loaded (for a GGUF: the converted
// .asmbin v2, byte-identical to tests/gguf_to_asmbin.py), then exit 0
Lsave:
    sub     sp, sp, #16
    mov     x9, #420                    // 0644
    str     x9, [sp]
    mov     x1, #0x601                  // O_WRONLY | O_CREAT | O_TRUNC
    bl      _open
    add     sp, sp, #16
    tbnz    w0, #31, Lsave_err
    mov     x23, x0
    GM      x9
    ldr     x24, [x9, #M_MM]
    ldr     x25, [x9, #M_SIZE]
1:  cbz     x25, 2f
    mov     x0, x23
    mov     x1, x24
    mov     x2, #(1 << 30)              // write() takes at most INT_MAX bytes
    cmp     x25, x2
    csel    x2, x25, x2, lo
    bl      _write
    cmp     x0, #0
    b.le    Lsave_err
    add     x24, x24, x0
    sub     x25, x25, x0
    b       1b
2:  mov     x0, x23
    bl      _close
    cbnz    w0, Lsave_err
    mov     w0, #0
    b       Lmain_ret
Lsave_err:
    mov     x0, #2
    ADDR    x1, s_err_save
    bl      _put_str
    mov     w0, #2
    b       Lmain_ret
Lload_fail:
    neg     x9, x0                      // 1..8
    sub     x9, x9, #1
    mov     x10, #7
    cmp     x9, x10
    csel    x9, x10, x9, hi
    ADDR    x10, Lerr_tab
    ldr     x1, [x10, x9, lsl #3]
    mov     x0, #2
    bl      _put_str
    mov     w0, #2
    b       Lmain_ret
Lgpu_fail:
    mov     w0, #4
    b       Lmain_ret
Lempty:
    mov     x0, #2
    ADDR    x1, s_err_empty
    bl      _put_str
    mov     w0, #3
    b       Lmain_ret

    .section __TEXT,__cstring
f_m:        .asciz "-m"
f_p:        .asciz "-p"
f_n:        .asciz "-n"
f_t:        .asciz "-t"
f_c:        .asciz "-c"
f_think:    .asciz "--think"
f_raw:      .asciz "--raw"
f_chat:     .asciz "--chat"
f_dump:     .asciz "--dump-logits"
f_ptoks:    .asciz "--print-tokens"
f_exact:    .asciz "--exact"
f_gpu:      .asciz "--gpu"
s_err_q4mode: .asciz "error: Q4 models (.asmbin v4) have no --exact mode (use the default mode or --gpu)\n"
s_err_gpu35: .asciz "error: --gpu does not run Qwen3.5 (.asmbin v3) models yet\n"
s_err_gpushape: .asciz "error: --gpu needs fp16 Q8_0 scales (.asmbin v2), head_dim | 256, dims % 64 == 0\n"
f_dumph:    .asciz "--dump-hidden"
f_dumpl:    .asciz "--dump-layers"
f_temp:     .asciz "--temp"
f_topp:     .asciz "--topp"
f_seed:     .asciz "--seed"
f_nobatch:  .asciz "--no-batch"
f_save:     .asciz "--write-asmbin"
f_engine:   .asciz "--model"
s_err_save: .asciz "error: cannot write the --write-asmbin file\n"
s_err_vocab: .asciz "error: vocabulary larger than the sampling buffer\n"
f_h:        .asciz "-h"
f_help:     .asciz "--help"
c_quit:     .asciz "/quit"
c_exit_s:   .asciz "/exit"
c_exit:     .asciz "exit"
c_clear:    .asciz "/clear"
c_new:      .asciz "/new"
c_reset:    .asciz "/reset"
c_think:    .asciz "/think"
c_nothink:  .asciz "/nothink"
s_def_prompt: .asciz "Hello!"
s_comma:    .asciz ","
s_nl:       .asciz "\n"
s_close_nl: .asciz ")\n"
s_ptoks:    .asciz "PROMPT_TOKENS:"
s_gtoks:    .asciz "GEN_TOKENS:"
s_prefill:  .asciz "[llm-asm] prefill: "
s_decode:   .asciz "[llm-asm] decode : "
s_in:       .asciz " tok in "
s_ms:       .asciz " ms ("
s_tps:      .asciz " tok/s)\n"
s_gpubusy:  .asciz "[gpu] GPU busy "
s_gpubusy2: .asciz " ms of "
s_gpubusy3: .asciz " ms wall (prefill + decode)\n"
s_chat_help: .asciz "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)\n"
s_chat_prompt: .asciz "\nllm-asm> "
s_cleared:  .asciz "[chat] history cleared (ctx=0/"
s_ctx_full: .asciz "[chat] context full, resetting KV-cache\n"
s_think_on: .asciz "[mode] think=1\n"
s_think_off: .asciz "[mode] think=0\n"
s_e1:       .asciz "error: cannot open the model file\n"
s_e2:       .asciz "error: model file is shorter than its header says (truncated?)\n"
s_e3:       .asciz "error: not an .asmbin v1..v4 or GGUF v2/v3 model (bad magic or version)\n"
s_e4:       .asciz "error: model header has invalid dimensions\n"
s_e5:       .asciz "error: out of memory (mmap)\n"
s_e6:       .asciz "error: unsupported model: needs Qwen3 with QK-norm, Q8_0 or Q4_0 / Q4_K (v4) weights, 2^19 merges (v3: Qwen3.5 as scripts/ASMBIN_V3.md)\n"
s_e7:       .asciz "error: a tensor or tokenizer table in the model header lies outside the file\n"
s_e8:       .asciz "error: unsupported GGUF: needs qwen3, Q8_0 weights, F32 norms and a byte-level BPE (gpt2) tokenizer\n"
s_err_empty: .asciz "error: empty prompt\n"
s_err_ctx:  .asciz "error: prompt does not fit the context (-c)\n"
s_usage:
    .ascii "usage: llm-asm -m model.asmbin|model.gguf [-p prompt] [-n max_new_tokens] [-t threads]\n"
    .ascii "               [-c ctx_len] [--think] [--raw] [--chat] [--dump-logits file]\n"
    .ascii "               [--print-tokens] [--exact] [--gpu] [--temp f] [--topp f] [--seed n]\n"
    .ascii "  -t 0 (default): one thread per performance core\n"
    .ascii "  --chat  : multi-turn REPL (/clear /think /nothink /quit), KV kept across turns\n"
    .ascii "  --exact : Q8_0 x FP32 activations (= x86 FAST_Q8=0), for verification\n"
    .ascii "  --gpu   : run the forward pass on Metal (FP32 activations, same math as --exact)\n"
    .ascii "  --temp  : temperature, 0 = greedy (default 0); --topp: top-p (default 0.95);\n"
    .ascii "            --seed: sampling PRNG seed (default 42)\n"
    .ascii "  --no-batch: CPU prefill token by token (default: batches of 32, same results)\n"
    .ascii "  --model ID: engine for asm-llm-server --engine (Engine ABI v1 on stdin/stdout;\n"
    .ascii "            the model file is -m, or ID itself)\n"
    .ascii "  --write-asmbin file: save the loaded model as .asmbin and exit (GGUF -> .asmbin v2)\n"
    .ascii "  debug   : --dump-hidden file (final normed hidden), --dump-layers file (x per layer)\n"
    .asciz "Qwen3 .asmbin v1/v2 (Q8_0) / v4 (Q4_0, Q4_K) or Qwen3 Q8_0 GGUF, greedy or top-p sampling, AArch64 NEON + Metal.\n"

    .section __DATA,__const
    .p2align 3
Lerr_tab:
    .quad   s_e1, s_e2, s_e3, s_e4, s_e5, s_e6, s_e7, s_e8

    .section __DATA,__data
    .p2align 3
g_opt:
    .quad   0, 0, 256, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    .long   0, 0                        // O_TEMP: 0.0f = greedy
    .long   0x3F733333, 0               // O_TOPP: 0.95f
    .quad   42                          // O_RNG: --seed default
    .quad   0                           // O_NOBATCH
    .quad   0                           // O_SAVE
    .quad   0                           // O_ENGINE

    .zerofill __DATA,__bss,g_ids,(MAX_TOKENS*4),6
    .zerofill __DATA,__bss,g_gen,(MAX_TOKENS*4),6
    .zerofill __DATA,__bss,g_inflight,8,3   // pipelined decode: committed cb or 0
    .zerofill __DATA,__bss,g_line,LINE_MAX,6
    .zerofill __DATA,__bss,g_probs,(PROBS_MAX*4),6
