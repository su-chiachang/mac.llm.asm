// ============================================================================
// tokenizer.S — byte-level BPE over the .asmbin merge table (port of
// shared/tokenizer.asm without --pretok; same algorithm as verify_ref.encode_bpe):
//   toks = byte_to_tok[bytes]; repeatedly merge the adjacent pair with the
//   lowest rank (first one on ties) until no pair is in the table.
// Merge table: 2^19 slots {u64 key=(l<<32)|r, u32 merged, u32 rank},
// slot = (key * 0x9E3779B97F4A7C15) >> 45, linear probing, rank ~0 = empty.
//
//   _tok_encode(const u8 *s, u64 len, u32 *out) -> count
//   _tok_chat_prompt(const u8 *s, u64 len, u64 think, u32 *out) -> count
//   _tok_encode_special(const u8 *s, u64 len, u32 *out) -> count
//                                         rendered text with control tokens
//   _tok_write(u64 fd, u64 id)            write the token's bytes
// ============================================================================

#include "engine.h"

    .text

FUNC(tok_encode)
    cbz     x1, 9f
    GM      x9
    ldr     x10, [x9, #M_B2T]
    ldr     x11, [x9, #M_HT]
    ldr     x12, [x9, #M_HTMASK]
    // bytes -> tokens
    mov     x13, #0
1:  ldrb    w14, [x0, x13]
    ldr     w14, [x10, x14, lsl #2]
    str     w14, [x2, x13, lsl #2]
    add     x13, x13, #1
    cmp     x13, x1
    b.lo    1b
    mov     x3, x1                      // n
    mov     x15, #0x7C15
    movk    x15, #0x7F4A, lsl #16
    movk    x15, #0x79B9, lsl #32
    movk    x15, #0x9E37, lsl #48       // FIB_MULT
2:  cmp     x3, #1
    b.ls    8f
    mov     w4, #-1                     // best rank
    mov     x5, #-1                     // best i
    mov     w6, #0                      // best merged
    mov     x7, #0                      // i
3:  add     x8, x7, #1
    cmp     x8, x3
    b.hs    6f
    ldr     w13, [x2, x7, lsl #2]
    ldr     w14, [x2, x8, lsl #2]
    orr     x13, x14, x13, lsl #32      // key
    mul     x14, x13, x15
    lsr     x14, x14, #45               // slot
4:  add     x16, x11, x14, lsl #4
    ldr     w17, [x16, #12]             // rank
    cmn     w17, #1
    b.eq    5f                          // empty: pair not mergeable
    ldr     x8, [x16]
    cmp     x8, x13
    b.eq    7f
    add     x14, x14, #1
    and     x14, x14, x12
    b       4b
7:  cmp     w17, w4
    b.hs    5f
    mov     w4, w17
    mov     x5, x7
    ldr     w6, [x16, #8]
5:  add     x7, x7, #1
    b       3b
6:  tbnz    x5, #63, 8f                 // no merge left
    str     w6, [x2, x5, lsl #2]
    add     x7, x5, #1                  // shift out[best+2..n) left by one
10: add     x8, x7, #1
    cmp     x8, x3
    b.hs    11f
    ldr     w13, [x2, x8, lsl #2]
    str     w13, [x2, x7, lsl #2]
    mov     x7, x8
    b       10b
11: sub     x3, x3, #1
    b       2b
8:  mov     x0, x3
    ret
9:  mov     x0, #0
    ret

// <|im_start|>user\n + BPE(s) + <|im_end|>\n<|im_start|>assistant\n
// [+ <think>\n\n</think>\n\n unless think]
FUNC(tok_chat_prompt)
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x19, x3                     // out
    mov     x20, x2                     // think
    mov     w9, #(TOK_IM_START & 0xFFFF)
    movk    w9, #(TOK_IM_START >> 16), lsl #16
    str     w9, [x19]
    mov     w9, #TOK_USER
    str     w9, [x19, #4]
    mov     w9, #TOK_NL
    str     w9, [x19, #8]
    add     x2, x19, #12
    bl      _tok_encode
    add     x9, x19, #12
    add     x9, x9, x0, lsl #2          // write pointer
    add     x10, x0, #3                 // count
    mov     w11, #(TOK_IM_END & 0xFFFF)
    movk    w11, #(TOK_IM_END >> 16), lsl #16
    str     w11, [x9], #4
    mov     w11, #TOK_NL
    str     w11, [x9], #4
    mov     w11, #(TOK_IM_START & 0xFFFF)
    movk    w11, #(TOK_IM_START >> 16), lsl #16
    str     w11, [x9], #4
    mov     w11, #(TOK_ASSISTANT & 0xFFFF)
    movk    w11, #(TOK_ASSISTANT >> 16), lsl #16
    str     w11, [x9], #4
    mov     w11, #TOK_NL
    str     w11, [x9], #4
    add     x10, x10, #5
    cbnz    x20, 1f
    mov     w11, #(TOK_THINK & 0xFFFF)
    movk    w11, #(TOK_THINK >> 16), lsl #16
    str     w11, [x9], #4
    mov     w11, #TOK_NLNL
    str     w11, [x9], #4
    mov     w11, #(TOK_THINK_END & 0xFFFF)
    movk    w11, #(TOK_THINK_END >> 16), lsl #16
    str     w11, [x9], #4
    mov     w11, #TOK_NLNL
    str     w11, [x9], #4
    add     x10, x10, #4
1:  mov     x0, x10
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// --engine (ABI v1): the server sends the chat template already rendered, with
// literal control-token spellings. Any spelling of ids 151643..151668
// (<|endoftext|> .. </think>, from the model's own token table; longest match
// at a '<') becomes that id; the text between them is _tok_encode'd. out needs
// room for len ids.
FUNC(tok_encode_special)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0                     // s
    mov     x20, x1                     // len
    mov     x21, x2                     // out
    mov     x22, #0                     // count
    mov     x23, #0                     // segment start
    mov     x24, #0                     // i
    GM      x9
    ldr     x27, [x9, #M_TOFFS]
    ldr     x28, [x9, #M_TBYTES]
1:  cmp     x24, x20
    b.hs    8f
    ldrb    w9, [x19, x24]
    cmp     w9, #'<'
    b.ne    6f
    mov     x25, #0                     // best length
    mov     x26, #0                     // best id
    mov     x10, #(TOK_ENDOFTEXT & 0xFFFF)
    movk    x10, #(TOK_ENDOFTEXT >> 16), lsl #16
2:  ldr     w11, [x27, x10, lsl #2]
    add     x12, x10, #1
    ldr     w12, [x27, x12, lsl #2]
    sub     x12, x12, x11               // its length
    cmp     x12, x25
    b.ls    5f                          // empty, or not longer than the best
    add     x13, x24, x12
    cmp     x13, x20
    b.hi    5f
    add     x11, x28, x11
    mov     x13, #0
3:  ldrb    w14, [x11, x13]
    add     x15, x24, x13
    ldrb    w15, [x19, x15]
    cmp     w14, w15
    b.ne    5f
    add     x13, x13, #1
    cmp     x13, x12
    b.lo    3b
    mov     x25, x12
    mov     x26, x10
5:  add     x10, x10, #1
    mov     x11, #(TOK_THINK_END & 0xFFFF)
    movk    x11, #(TOK_THINK_END >> 16), lsl #16
    cmp     x10, x11
    b.ls    2b
    cbz     x25, 6f
    add     x0, x19, x23                // flush the text before it
    sub     x1, x24, x23
    add     x2, x21, x22, lsl #2
    bl      _tok_encode
    add     x22, x22, x0
    str     w26, [x21, x22, lsl #2]
    add     x22, x22, #1
    add     x24, x24, x25
    mov     x23, x24
    b       1b
6:  add     x24, x24, #1
    b       1b
8:  add     x0, x19, x23
    sub     x1, x24, x23
    add     x2, x21, x22, lsl #2
    bl      _tok_encode
    add     x0, x22, x0
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

FUNC(tok_write)
    GM      x9
    ldr     x10, [x9, #M_VOCAB]
    cmp     x1, x10
    b.hs    1f
    ldr     x10, [x9, #M_TOFFS]
    ldr     w11, [x10, x1, lsl #2]
    add     x12, x1, #1
    ldr     w12, [x10, x12, lsl #2]
    sub     x2, x12, x11
    cbz     x2, 1f
    ldr     x10, [x9, #M_TBYTES]
    add     x1, x10, x11
    b       _write
1:  ret
