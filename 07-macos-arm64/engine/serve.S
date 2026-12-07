// ============================================================================
// serve.S — llm-asm as an asm-llm-server engine (Engine ABI v1, M5.6;
// 00-engine/runtime/http-server/engine_abi.inc and README "Engine ABI v1").
//
//   asm-llm-server --engine build/llm-asm --model ID [--engine-arg -m
//                  --engine-arg model.gguf|.asmbin] [--engine-arg --gpu ...]
// The server starts the child as `llm-asm --model ID [extra args]`; --model
// selects this mode (main.S), and names the model file unless -m does.
//
// Frames on stdin / stdout: 16-byte header {u32 kind, u32 payload bytes,
// u64 request id} + payload; one command outstanding, one reply each:
//   BEGIN  {u32 max_tokens, f32 temperature, rendered UTF-8 prompt}
//          -> READY {u32 prompt tokens, u32 cached tokens}, or ERROR (empty
//             prompt, prompt that does not fit the context)
//   NEXT   -> TOKEN {raw bytes of one token} | END (EOS or a full context)
//   CANCEL -> ACK
// The prompt is tokenized with its control-token spellings
// (_tok_encode_special). Prefix KV reuse: the ids already in the KV cache
// (prompt + fed tokens of the previous request) that match the new prompt
// are kept; at least the last prompt token is prefilled, for its logits.
// Qwen3.5 (v3): its recurrent DeltaNet state only moves forward, so the cache
// is kept only if the new prompt extends every id fed so far; otherwise it is
// rebuilt from position 0 (which zeroes the state).
// NEXT feeds the previous token (lazily, so a TOKEN goes out as soon as it is
// chosen), then samples at the request's temperature (0 = greedy; top-p and
// the PRNG as in the CLI: --topp, --seed). max_tokens and stop sequences are
// the server's. EOF on stdin: shutdown (exit 0); a malformed frame: exit 1.
// stdout carries frames only; diagnostics go to stderr.
// ============================================================================

#include "engine.h"

#define ABI_BEGIN       0x1001
#define ABI_NEXT        0x1002
#define ABI_CANCEL      0x1003
#define ABI_READY       0x1101
#define ABI_TOKEN       0x1102
#define ABI_END         0x1103
#define ABI_ACK         0x1104
#define ABI_ERROR       0x1105
#define ABI_MAX_PROMPT  131072
#define ABI_MAX_PIECE   4096
#define HIST_MAX        65536       // ids kept for prefix reuse (and the context cap)

    .text

// Lread_full(buf x0, n x1) -> x0 = 0 ok | 1 EOF before any byte | -1 error / EOF inside
Lread_full:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, #0
1:  cmp     x21, x20
    b.hs    8f
    mov     x0, #0
    add     x1, x19, x21
    sub     x2, x20, x21
    bl      _read
    cmp     x0, #0
    b.lt    7f
    b.eq    6f
    add     x21, x21, x0
    b       1b
6:  cmp     x21, #0
    cset    x0, eq
    cbnz    x0, 9f                      // clean EOF
7:  mov     x0, #-1
    b       9f
8:  mov     x0, #0
9:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// Lreply(kind w0, payload x1, len x2): one frame with the current request id.
// A failed write (server gone) exits.
Lreply:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    str     x21, [sp, #32]
    ADDR    x19, Ltx
    str     w0, [x19]
    str     w2, [x19, #4]
    ADDR    x9, Lhdr
    ldr     x9, [x9, #8]
    str     x9, [x19, #8]
    mov     x9, #0
1:  cmp     x9, x2
    b.hs    2f
    ldrb    w10, [x1, x9]
    add     x11, x19, #16
    strb    w10, [x11, x9]
    add     x9, x9, #1
    b       1b
2:  add     x20, x2, #16                // bytes left
3:  cbz     x20, 4f
    mov     x0, #1
    mov     x1, x19
    mov     x2, x20
    bl      _write
    cmp     x0, #0
    b.le    5f
    add     x19, x19, x0
    sub     x20, x20, x0
    b       3b
4:  ldr     x21, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
5:  mov     w0, #1
    bl      _exit

// _serve_abi() -> x0 exit status (0 = stdin closed, 1 = protocol error)
FUNC(serve_abi)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    GM      x27
    ldr     x22, [x27, #M_CTX]          // limit: KV capacity, at most HIST_MAX
    mov     x9, #HIST_MAX
    cmp     x22, x9
    csel    x22, x9, x22, hi
    mov     x19, #0                     // ids in the KV cache (Lhist[0..x19))
    mov     x20, #-1                    // chosen token not yet fed, or -1
    mov     x21, #0                     // a request is open
    ADDR    x28, Lhist
    mov     x0, #2
    ADDR    x1, s_ready
    bl      _put_str

Lcmd:
    ADDR    x0, Lhdr
    mov     x1, #16
    bl      Lread_full
    cmp     x0, #1
    b.eq    Lshutdown
    cbnz    x0, Lfatal
    ADDR    x9, Lhdr
    ldr     w23, [x9]                   // kind
    ldr     w24, [x9, #4]               // payload bytes
    mov     w10, #ABI_BEGIN
    cmp     w23, w10
    b.eq    Lbegin
    cbnz    w24, Lfatal                 // NEXT / CANCEL carry nothing
    mov     w10, #ABI_NEXT
    cmp     w23, w10
    b.eq    Lnext
    mov     w10, #ABI_CANCEL
    cmp     w23, w10
    b.ne    Lfatal
    mov     x20, #-1                    // CANCEL: drop the decode state
    mov     x21, #0
    mov     w0, #ABI_ACK
    mov     x1, #0
    mov     x2, #0
    bl      Lreply
    b       Lcmd

Lbegin:
    cmp     w24, #8
    b.lo    Lfatal
    mov     w9, #((8 + ABI_MAX_PROMPT) & 0xFFFF)
    movk    w9, #((8 + ABI_MAX_PROMPT) >> 16), lsl #16
    cmp     w24, w9
    b.hi    Lfatal
    ADDR    x0, Lpay
    mov     x1, x24
    bl      Lread_full
    cbnz    x0, Lfatal
    mov     x20, #-1                    // BEGIN supersedes the previous request
    mov     x21, #0
    ADDR    x9, Lpay
    ldr     w10, [x9, #4]
    ADDR    x11, Ltemp
    str     w10, [x11]
    add     x0, x9, #8
    sub     x1, x24, #8
    ADDR    x2, Lids
    bl      _tok_encode_special
    mov     x25, x0                     // n
    cbz     x25, Lerror
    cmp     x25, x22
    b.hs    Lerror                      // no room left to generate
    ADDR    x23, Lids
    mov     x26, #0                     // common prefix with the KV cache
1:  cmp     x26, x19
    b.hs    2f
    cmp     x26, x25
    b.hs    2f
    ldr     w9, [x23, x26, lsl #2]
    ldr     w10, [x28, x26, lsl #2]
    cmp     w9, w10
    b.ne    2f
    add     x26, x26, #1
    b       1b
2:  ldr     x9, [x27, #M_ARCH35]
    cbz     x9, 5f
    // Qwen3.5: the DeltaNet state cannot be rolled back (nor fed a token
    // twice): reuse only when the prompt strictly extends every fed id
    cmp     x26, x19
    ccmp    x26, x25, #2, eq            // L == hist_n and L < n (else C=1: not lo)
    csel    x26, x26, xzr, lo
    b       6f
5:  sub     x9, x25, #1
    cmp     x26, x9
    csel    x26, x9, x26, hi            // prefill at least the last prompt token
6:  mov     x9, x26
3:  cmp     x9, x25
    b.hs    4f
    ldr     w10, [x23, x9, lsl #2]
    str     w10, [x28, x9, lsl #2]
    add     x9, x9, #1
    b       3b
4:  mov     x19, x25
    add     x0, x23, x26, lsl #2
    sub     x1, x25, x26
    mov     x2, x26
    bl      _prefill_ids
    mov     x21, #1
    ADDR    x1, Lpay                    // READY {n, cached}
    str     w25, [x1]
    str     w26, [x1, #4]
    mov     w0, #ABI_READY
    mov     x2, #8
    bl      Lreply
    b       Lcmd

Lnext:
    cbz     x21, Lerror
    tbnz    x20, #63, 1f
    cmp     x19, x22
    b.hs    Lend                        // context full
    mov     x0, x20                     // feed the previous token
    mov     x1, x19
    mov     x2, #1
    bl      _transformer_forward
    str     w20, [x28, x19, lsl #2]
    add     x19, x19, #1
    mov     x20, #-1
1:  ldr     x0, [x27, #M_LOGITS]
    ldr     x1, [x27, #M_NPICK]
    ADDR    x9, Ltemp
    ldr     s0, [x9]
    bl      _pick_temp
    ldr     x9, [x27, #M_EOS1]
    cmp     x0, x9
    b.eq    Lend
    ldr     x9, [x27, #M_EOS2]
    cmp     x0, x9
    b.eq    Lend
    mov     x20, x0
    ldr     x9, [x27, #M_TOFFS]         // TOKEN: the token's raw bytes
    ldr     w10, [x9, x0, lsl #2]
    add     x11, x0, #1
    ldr     w11, [x9, x11, lsl #2]
    sub     x2, x11, x10
    mov     x12, #ABI_MAX_PIECE
    cmp     x2, x12
    csel    x2, x12, x2, hi
    ldr     x1, [x27, #M_TBYTES]
    add     x1, x1, x10
    mov     w0, #ABI_TOKEN
    bl      Lreply
    b       Lcmd
Lend:
    mov     x20, #-1
    mov     x21, #0
    mov     w0, #ABI_END
    mov     x1, #0
    mov     x2, #0
    bl      Lreply
    b       Lcmd
Lerror:
    mov     x20, #-1
    mov     x21, #0
    mov     w0, #ABI_ERROR
    mov     x1, #0
    mov     x2, #0
    bl      Lreply
    b       Lcmd

Lfatal:
    mov     x0, #2
    ADDR    x1, s_badframe
    bl      _put_str
    mov     x0, #1
    b       Lsret
Lshutdown:
    mov     x0, #0
Lsret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

    .section __TEXT,__cstring
s_ready:    .asciz "[llm-asm] engine ABI v1 ready\n"
s_badframe: .asciz "[llm-asm] engine: malformed frame from the server\n"

    .zerofill __DATA,__bss,Lhdr,16,3
    .zerofill __DATA,__bss,Ltemp,8,3
    .zerofill __DATA,__bss,Ltx,(16 + ABI_MAX_PIECE),4
    .zerofill __DATA,__bss,Lpay,(8 + ABI_MAX_PROMPT),4
    .zerofill __DATA,__bss,Lids,(4 * ABI_MAX_PROMPT),4
    .zerofill __DATA,__bss,Lhist,(4 * HIST_MAX),4
