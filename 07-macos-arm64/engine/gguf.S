// ============================================================================
// gguf.S — direct loading of official Qwen3 GGUF files (M5.5).
//
//   _gguf_image(const u8 *gguf, u64 size) -> x0 = image ptr, x1 = image size
//       | x0 = -2 truncated | -3 GGUF version not 2/3 | -4 bad dims
//       | -5 out of memory | -7 a tensor lies outside the file
//       | -8 unsupported GGUF (not qwen3 / gpt2 tokenizer, a tensor missing,
//            not Q8_0 / F32, a token piece that is not byte-level, ...)
//
// The GGUF is not used in place: it is converted, once, into the in-memory
// .asmbin v2 image that scripts/export_weights.py would write (128-byte
// header, tokenizer blob, row-split Q8_0 tensors, 64-byte aligned layers of
// uniform stride), and model_load then runs on that image unchanged. The
// image is byte for byte what tests/gguf_to_asmbin.py writes:
//   - header: max_seq_len = min(4096, qwen3.context_length), EOS 151645 /
//     151643, merge table 2^19 slots, flags TIED (no output.weight) | QK_NORM
//     | FP16; output.weight, when present, is the untied LM head;
//   - tokenizer (export_weights.build_tokenizer_blob): NORMAL pieces are
//     byte-unicode decoded (GPT-2 bytes_to_unicode), CONTROL / USER_DEFINED
//     kept as UTF-8, all other types (UNUSED padding ...) empty; merges "a b"
//     looked up through a temporary FNV-1a string hash and inserted in rank
//     order (so the table matches Python's slot for slot);
//   - Q8_0 (GGUF block: fp16 d, 32 x int8) -> row [K int8][K/32 fp16].
// GGUF: magic, u32 version, u64 n_tensors, u64 n_kv; KV {str key, u32 type,
// value}; tensor infos {str name, u32 n_dims, u64 ne[n_dims], u32 type, u64
// offset}; data at the next general.alignment (default 32) boundary.
// Every read is bounds checked; nested arrays are refused.
// ============================================================================

#include "engine.h"

#define GGML_F32    0
#define GGML_Q8_0   8
#define TT_NORMAL   1
#define TT_CONTROL  3
#define TT_USER     4
#define NSUF        11          // tensors per layer
#define SH_BITS     19          // token string hash: 2^19 u32 slots (id + 1)
#define MAXSEQ_CAP  4096        // = export_weights.py --max-seq-len default

// parser state Lgs (x28)
#define GS_BASE     0
#define GS_END      8
#define GS_SP       16
#define GS_NT       24
#define GS_NL       32          // 7 integer params, in Lkeys order 5..11
#define GS_CTX      40
#define GS_DIM      48
#define GS_HID      56
#define GS_NH       64
#define GS_NKV      72
#define GS_HD       80
#define GS_EPS      88          // f32
#define GS_THETA    92          // f32
#define GS_ALIGN    96
#define GS_SEEN     104
#define GS_TOKP     112         // first string of tokenizer.ggml.tokens
#define GS_TOKN     120
#define GS_TTP      128         // tokenizer.ggml.token_type (i32 / u32)
#define GS_TTN      136
#define GS_MGP      144         // first string of tokenizer.ggml.merges
#define GS_MGN      152
#define GS_DATA     160
#define GS_TMP      168
#define GS_TMPSZ    176
#define GS_TT       184         // tensor-info pointers [3 + nl * NSUF]
#define GS_TPTR     192         // token string pointers [tokn]
#define GS_SH       200         // string hash
#define GS_VOCAB    208
#define GS_TB       216         // decoded token bytes
#define GS_IMG      224
#define GS_ISZ      232
#define GS_OOFFS    240         // tokenizer blob offsets
#define GS_OBYTES   248
#define GS_OHT      256
#define GS_OEMB     264         // image offsets
#define GS_OLAY     272
#define GS_STRIDE   280
#define GS_OFN      288
#define GS_OHEAD    296
#define GS_LOFF     304         // [NSUF] offsets inside a layer
#define GS_MK       392         // [7] K of q k v o gate up down
#define GS_MM       448         // [7] M
#define GS_U2B      512         // u16[324]: codepoint -> byte (0x100 = none)
#define GS_B2U      1160        // u16[256]: byte -> codepoint
#define GS_SIZE     1672
#define SEEN_ALL    0x3FFF      // Lkeys 0..13 are required

    .text

.macro NEEDI n                  // n bytes left at the cursor x19 (end x20)
    sub     x16, x20, x19
    cmp     x16, #\n
    b.lo    Lg_trunc
.endm
.macro NEEDR r
    sub     x16, x20, x19
    cmp     x16, \r
    b.lo    Lg_trunc
.endm
.macro LDGS reg, f
    ldr     \reg, [x28, #\f]
.endm
.macro STGS reg, f
    str     \reg, [x28, #\f]
.endm
.macro ALIGN64 r
    add     \r, \r, #63
    and     \r, \r, #~63
.endm

// Lskip(w0 = value type): advance x19 over one value. Leaf (x9-x12, x16).
Lskip:
    cmp     w0, #8
    b.eq    2f
    cmp     w0, #9
    b.eq    3f
    cmp     w0, #12
    b.hi    Lg_unsup
    ADDR    x9, Lwidth
    ldrb    w9, [x9, w0, uxtw]
    NEEDR   x9
    add     x19, x19, x9
    ret
2:  NEEDI   8                       // string: u64 len + bytes
    ldr     x9, [x19], #8
    NEEDR   x9
    add     x19, x19, x9
    ret
3:  NEEDI   12                      // array: u32 type, u64 count, elements
    ldr     w10, [x19]
    ldur    x11, [x19, #4]
    add     x19, x19, #12
    cmp     w10, #8
    b.eq    5f
    cmp     w10, #12
    b.hi    Lg_unsup
    cmp     w10, #9
    b.eq    Lg_unsup                // nested arrays: none in Qwen3 GGUFs
    ADDR    x9, Lwidth
    ldrb    w9, [x9, w10, uxtw]
    umulh   x12, x11, x9
    cbnz    x12, Lg_trunc
    mul     x12, x11, x9
    NEEDR   x12
    add     x19, x19, x12
    ret
5:  cbz     x11, 6f
    NEEDI   8
    ldr     x9, [x19], #8
    NEEDR   x9
    add     x19, x19, x9
    sub     x11, x11, #1
    b       5b
6:  ret

// Lkey(x0 = str, x1 = len, x2 = table) -> w0 = index in the table, or -1.
// Table: {u8 len, bytes}..., u8 0. Leaf (x9-x14).
Lkey:
    mov     x9, x2
    mov     w10, #0
1:  ldrb    w11, [x9], #1
    cbz     w11, 8f
    cmp     x11, x1
    b.ne    4f
    mov     x12, #0
2:  ldrb    w13, [x9, x12]
    ldrb    w14, [x0, x12]
    cmp     w13, w14
    b.ne    4f
    add     x12, x12, #1
    cmp     x12, x11
    b.lo    2b
    mov     w0, w10
    ret
4:  add     x9, x9, x11
    add     w10, w10, #1
    b       1b
8:  mov     w0, #-1
    ret

// Lint(w0 = type, x1 = value ptr) -> x0. u32 / i32 / u64 / i64.
Lint:
    cmp     w0, #4
    b.eq    1f
    cmp     w0, #5
    b.eq    1f
    cmp     w0, #10
    b.eq    2f
    cmp     w0, #11
    b.ne    Lg_unsup
2:  ldr     x0, [x1]
    ret
1:  ldr     w0, [x1]
    ret

// Lflt(w0 = type, x1 = value ptr) -> s0. f32 / f64.
Lflt:
    cmp     w0, #6
    b.ne    1f
    ldr     s0, [x1]
    ret
1:  cmp     w0, #12
    b.ne    Lg_unsup
    ldr     d0, [x1]
    fcvt    s0, d0
    ret

// Lstr_is(x0 = value ptr (u64 len, bytes), x1 = table entry {u8 len, bytes}) -> Z set if equal
Lstr_is:
    ldr     x9, [x0], #8
    ldrb    w10, [x1], #1
    cmp     x9, x10
    b.ne    9f
    mov     x11, #0
1:  cmp     x11, x10
    b.hs    8f
    ldrb    w12, [x0, x11]
    ldrb    w13, [x1, x11]
    add     x11, x11, #1
    cmp     w12, w13
    b.eq    1b
    ret                                 // ne
8:  cmp     xzr, xzr                    // eq
9:  ret

// Ltname(x0 = name, x1 = len) -> x0 = tensor slot or -1:
//   0 token_embd, 1 output_norm, 2 output, 3 + l * NSUF + s for blk.<l>.<suffix s>.weight
Ltname:
    mov     x15, x30
    mov     x3, x0                      // Lkey keeps x1, x3-x5
    ADDR    x2, Ltop
    bl      Lkey
    tbz     w0, #31, 9f
    cmp     x1, #6
    b.lo    8f
    ldr     w9, [x3]
    mov     w10, #0x6C62                // "blk."
    movk    w10, #0x2E6B, lsl #16
    cmp     w9, w10
    b.ne    8f
    mov     x9, #4                      // layer number: 1-3 digits
    mov     x5, #0
1:  cmp     x9, x1
    b.hs    8f
    ldrb    w11, [x3, x9]
    cmp     w11, #'.'
    b.eq    2f
    sub     w11, w11, #'0'
    cmp     w11, #9
    b.hi    8f
    mov     x12, #10
    madd    x5, x5, x12, x11
    add     x9, x9, #1
    cmp     x9, #7
    b.hi    8f
    b       1b
2:  cmp     x9, #4
    b.eq    8f
    LDGS    x11, GS_NL
    cmp     x5, x11
    b.hs    8f
    add     x9, x9, #1
    add     x0, x3, x9
    sub     x1, x1, x9
    ADDR    x2, Lsuffix
    bl      Lkey
    tbnz    w0, #31, 8f
    mov     x9, #NSUF
    madd    x0, x5, x9, x0
    add     x0, x0, #3
    mov     x30, x15
    ret
8:  mov     x0, #-1
9:  sxtw    x0, w0
    mov     x30, x15
    ret

// Ltensor(x0 = slot, x1 = ne0, x2 = ne1 (0: 1-D), w3 = type) -> x0 = data ptr. Leaf.
Ltensor:
    LDGS    x9, GS_TT
    ldr     x9, [x9, x0, lsl #3]
    cbz     x9, Lg_unsup                // missing tensor
    ldr     w10, [x9]                   // n_dims
    ldur    x11, [x9, #4]
    cmp     x11, x1
    b.ne    Lg_unsup
    cbnz    x2, 1f
    cmp     w10, #1
    b.ne    Lg_unsup
    add     x12, x9, #12
    lsl     x13, x1, #2                 // F32 bytes
    b       2f
1:  cmp     w10, #2
    b.ne    Lg_unsup
    ldur    x11, [x9, #12]
    cmp     x11, x2
    b.ne    Lg_unsup
    add     x12, x9, #20
    lsr     x13, x1, #5
    mul     x13, x13, x2
    mov     x14, #34                    // Q8_0 block bytes
    mul     x13, x13, x14
2:  ldr     w14, [x12]
    cmp     w14, w3
    b.ne    Lg_unsup                    // wrong type (only F32 norms, Q8_0 matrices)
    ldur    x14, [x12, #4]              // offset in the data section
    LDGS    x0, GS_DATA
    adds    x0, x0, x14
    b.cs    Lg_range
    adds    x14, x0, x13
    b.cs    Lg_range
    LDGS    x9, GS_END
    cmp     x14, x9
    b.hi    Lg_range
    ret

// Lq8(x0 = dst, x1 = GGUF Q8_0 src, x2 = rows, x3 = K): blocks -> row-split rows. Leaf.
Lq8:
    lsr     x4, x3, #5
    add     x5, x3, x3, lsr #4
1:  cbz     x2, 9f
    mov     x6, x0
    add     x7, x0, x3
    mov     x8, x4
2:  ldrh    w9, [x1]
    ldur    q0, [x1, #2]
    ldur    q1, [x1, #18]
    add     x1, x1, #34
    stp     q0, q1, [x6], #32
    strh    w9, [x7], #2
    subs    x8, x8, #1
    b.ne    2b
    add     x0, x0, x5
    sub     x2, x2, #1
    b       1b
9:  ret

// Lcopy(x0 = dst, x1 = src, x2 = bytes, a multiple of 4). Leaf.
Lcopy:
    cbz     x2, 9f
1:  ldr     w9, [x1], #4
    str     w9, [x0], #4
    subs    x2, x2, #4
    b.ne    1b
9:  ret

// Ldec(x0 = piece, x1 = len, x2 = dst or 0) -> x0 = decoded bytes, or -1 when
// a character is not one of the 256 byte-unicode codepoints. Leaf.
Ldec:
    mov     x9, #0
    mov     x10, #0
    add     x15, x28, #GS_U2B
1:  cmp     x9, x1
    b.hs    8f
    ldrb    w11, [x0, x9]
    add     x9, x9, #1
    cmp     w11, #0x80
    b.lo    2f
    sub     w12, w11, #0xC2             // 2-byte UTF-8 up to U+017F
    cmp     w12, #3
    b.hi    9f
    cmp     x9, x1
    b.hs    9f
    ldrb    w13, [x0, x9]
    add     x9, x9, #1
    and     w14, w13, #0xC0
    cmp     w14, #0x80
    b.ne    9f
    and     w11, w11, #0x1F
    and     w13, w13, #0x3F
    orr     w11, w13, w11, lsl #6
    cmp     w11, #324
    b.hs    9f
2:  ldrh    w12, [x15, x11, lsl #1]
    tbnz    w12, #8, 9f
    cbz     x2, 3f
    strb    w12, [x2, x10]
3:  add     x10, x10, #1
    b       1b
8:  mov     x0, x10
    ret
9:  mov     x0, #-1
    ret

// Lfind(x0 = a, x1 = la, x2 = b, x3 = lb) -> x0 = slot of the string a ++ b in
// the token string hash, x1 = its entry (token id + 1) or 0 when absent. Leaf.
Lfind:
    mov     x9, #0x2325                 // FNV-1a 64
    movk    x9, #0x8422, lsl #16
    movk    x9, #0x9ce4, lsl #32
    movk    x9, #0xcbf2, lsl #48
    mov     x10, #0x01b3
    movk    x10, #0x100, lsl #32
    mov     x11, #0
1:  cmp     x11, x1
    b.hs    2f
    ldrb    w12, [x0, x11]
    eor     x9, x9, x12
    mul     x9, x9, x10
    add     x11, x11, #1
    b       1b
2:  mov     x11, #0
3:  cmp     x11, x3
    b.hs    4f
    ldrb    w12, [x2, x11]
    eor     x9, x9, x12
    mul     x9, x9, x10
    add     x11, x11, #1
    b       3b
4:  lsr     x9, x9, #(64 - SH_BITS)     // slot
    LDGS    x10, GS_SH
    LDGS    x11, GS_TPTR
    add     x4, x1, x3                  // total length
5:  ldr     w12, [x10, x9, lsl #2]
    cbz     w12, 8f
    sub     w13, w12, #1
    ldr     x13, [x11, x13, lsl #3]     // token string: u64 len, bytes
    ldr     x14, [x13], #8
    cmp     x14, x4
    b.ne    7f
    mov     x14, #0
6:  cmp     x14, x1
    b.hs    61f
    ldrb    w5, [x13, x14]
    ldrb    w6, [x0, x14]
    cmp     w5, w6
    b.ne    7f
    add     x14, x14, #1
    b       6b
61: add     x13, x13, x1
    mov     x14, #0
62: cmp     x14, x3
    b.hs    8f                          // equal
    ldrb    w5, [x13, x14]
    ldrb    w6, [x2, x14]
    cmp     w5, w6
    b.ne    7f
    add     x14, x14, #1
    b       62b
7:  add     x9, x9, #1
    and     x9, x9, #((1 << SH_BITS) - 1)
    b       5b
8:  mov     x0, x9
    mov     x1, x12
    ret

FUNC(gguf_image)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    ADDR    x28, Lgs
    mov     x9, #0
1:  str     xzr, [x28, x9]
    add     x9, x9, #8
    cmp     x9, #GS_SIZE
    b.lo    1b
    STGS    x0, GS_BASE
    add     x20, x0, x1
    STGS    x20, GS_END
    mov     x9, sp
    STGS    x9, GS_SP
    mov     x19, x0
    mov     x9, #32
    STGS    x9, GS_ALIGN

    // ---- header ----
    NEEDI   24
    ldr     w9, [x19, #4]
    sub     w9, w9, #2
    cmp     w9, #1
    b.hi    Lg_ver                      // GGUF v2 or v3 (v1 has u32 counts)
    ldr     x9, [x19, #8]
    STGS    x9, GS_NT
    ldr     x21, [x19, #16]             // n_kv
    add     x19, x19, #24

    // ---- metadata ----
Lkv:
    cbz     x21, Lkv_done
    NEEDI   8
    ldr     x23, [x19], #8              // key
    NEEDR   x23
    mov     x22, x19
    add     x19, x19, x23
    NEEDI   4
    ldr     w24, [x19], #4              // value type
    mov     x25, x19                    // value
    mov     w0, w24
    bl      Lskip
    mov     x0, x22
    mov     x1, x23
    ADDR    x2, Lkeys
    bl      Lkey
    tbnz    w0, #31, Lkv_next
    mov     w26, w0
    LDGS    x9, GS_SEEN
    mov     x10, #1
    lsl     x10, x10, x26
    orr     x9, x9, x10
    STGS    x9, GS_SEEN
    cmp     w26, #1
    b.hi    2f
    cmp     w24, #8                     // 0 architecture "qwen3", 1 tokenizer "gpt2"
    b.ne    Lg_unsup
    mov     x0, x25
    ADDR    x1, Lv_qwen3
    ADDR    x9, Lv_gpt2
    cmp     w26, #0
    csel    x1, x1, x9, eq
    bl      Lstr_is
    b.ne    Lg_unsup
    b       Lkv_next
2:  cmp     w26, #4
    b.hi    3f
    cmp     w24, #9                     // 2 tokens, 3 token_type, 4 merges: arrays
    b.ne    Lg_unsup
    ldr     w9, [x25]
    ldur    x10, [x25, #4]
    add     x11, x25, #12
    cmp     w26, #3
    b.eq    21f
    cmp     w9, #8                      // tokens / merges: strings
    b.ne    Lg_unsup
    cmp     w26, #2
    b.ne    22f
    STGS    x11, GS_TOKP
    STGS    x10, GS_TOKN
    b       Lkv_next
22: STGS    x11, GS_MGP
    STGS    x10, GS_MGN
    b       Lkv_next
21: sub     w9, w9, #4                  // token_type: u32 / i32
    cmp     w9, #1
    b.hi    Lg_unsup
    STGS    x11, GS_TTP
    STGS    x10, GS_TTN
    b       Lkv_next
3:  cmp     w26, #11
    b.hi    4f
    mov     w0, w24                     // 5..11 integer params
    mov     x1, x25
    bl      Lint
    sub     w9, w26, #5
    add     x10, x28, #GS_NL
    str     x0, [x10, x9, lsl #3]
    b       Lkv_next
4:  cmp     w26, #13
    b.hi    5f
    mov     w0, w24                     // 12 eps, 13 rope base
    mov     x1, x25
    bl      Lflt
    cmp     w26, #12
    add     x9, x28, #GS_EPS
    add     x10, x28, #GS_THETA
    csel    x9, x9, x10, eq
    str     s0, [x9]
    b       Lkv_next
5:  mov     w0, w24                     // 14 general.alignment
    mov     x1, x25
    bl      Lint
    STGS    x0, GS_ALIGN
Lkv_next:
    sub     x21, x21, #1
    b       Lkv
Lkv_done:
    LDGS    x9, GS_SEEN
    and     x9, x9, #SEEN_ALL
    mov     x10, #SEEN_ALL
    cmp     x9, x10
    b.ne    Lg_unsup
    LDGS    x9, GS_ALIGN                // power of two, 8 .. 64 KiB
    cmp     x9, #8
    b.lo    Lg_unsup
    cmp     x9, #65536
    b.hi    Lg_unsup
    sub     x10, x9, #1
    tst     x9, x10
    b.ne    Lg_unsup

    // ---- dimensions (model_load checks them again on the image) ----
    LDGS    x9, GS_NL
    sub     x10, x9, #1
    cmp     x10, #254
    b.hi    Lg_dim                      // 1..255 layers
    mov     x11, #16384
    LDGS    x9, GS_DIM
    bl      Ldim_ok
    LDGS    x9, GS_HID
    bl      Ldim_ok
    LDGS    x9, GS_HD
    bl      Ldim_ok
    LDGS    x9, GS_NH
    LDGS    x10, GS_NKV
    cbz     x9, Lg_dim
    cbz     x10, Lg_dim
    udiv    x12, x9, x10
    msub    x12, x12, x10, x9
    cbnz    x12, Lg_dim
    cmp     x9, x11
    b.hi    Lg_dim
    LDGS    x12, GS_HD
    mul     x9, x9, x12
    cmp     x9, x11
    b.hi    Lg_dim                      // q_dim <= 16384
    LDGS    x9, GS_CTX
    cbz     x9, Lg_dim
    LDGS    x9, GS_TOKN                 // tokens 1 .. 2^20
    sub     x10, x9, #1
    cmp     x10, #(1 << 20)
    b.hs    Lg_unsup
    LDGS    x10, GS_TTN
    cmp     x9, x10
    b.ne    Lg_unsup
    LDGS    x9, GS_MGN
    cmp     x9, #(1 << 19)              // merge table 2^19 slots: at least one stays empty
    b.hs    Lg_unsup

    // ---- temporary tables ----
    LDGS    x9, GS_NL
    mov     x10, #NSUF
    madd    x22, x9, x10, xzr
    add     x22, x22, #3
    lsl     x22, x22, #3                // tensor table bytes
    LDGS    x23, GS_TOKN
    lsl     x23, x23, #3                // token pointers
    add     x0, x22, x23
    add     x0, x0, #(4 << SH_BITS)
    STGS    x0, GS_TMPSZ
    mov     x1, x0
    mov     x0, #0
    mov     x2, #3                      // PROT_READ | PROT_WRITE
    mov     x3, #0x1002                 // MAP_ANON | MAP_PRIVATE
    mov     x4, #-1
    mov     x5, #0
    bl      _mmap
    cmn     x0, #1
    b.eq    Lg_oom
    STGS    x0, GS_TMP
    STGS    x0, GS_TT
    add     x9, x0, x22
    STGS    x9, GS_TPTR
    add     x9, x9, x23
    STGS    x9, GS_SH

    // ---- tensor infos ----
    LDGS    x21, GS_NT
Lti:
    cbz     x21, Lti_done
    NEEDI   8
    ldr     x23, [x19], #8
    NEEDR   x23
    mov     x22, x19
    add     x19, x19, x23
    mov     x25, x19                    // entry: n_dims
    NEEDI   4
    ldr     w9, [x19], #4
    cbz     w9, Lg_unsup
    cmp     w9, #4
    b.hi    Lg_unsup
    lsl     x9, x9, #3
    add     x9, x9, #12                 // dims, u32 type, u64 offset
    NEEDR   x9
    add     x19, x19, x9
    mov     x0, x22
    mov     x1, x23
    bl      Ltname
    tbnz    x0, #63, 1f
    LDGS    x9, GS_TT
    str     x25, [x9, x0, lsl #3]
1:  sub     x21, x21, #1
    b       Lti
Lti_done:
    LDGS    x9, GS_BASE
    sub     x10, x19, x9
    LDGS    x11, GS_ALIGN
    sub     x11, x11, #1
    add     x10, x10, x11
    bic     x10, x10, x11
    add     x10, x9, x10
    cmp     x10, x20
    b.hi    Lg_trunc
    STGS    x10, GS_DATA

    // ---- vocab = rows of token_embd; tied unless output.weight exists ----
    LDGS    x9, GS_TT
    ldr     x10, [x9]
    cbz     x10, Lg_unsup
    ldr     w11, [x10]
    cmp     w11, #2
    b.ne    Lg_unsup
    ldur    x11, [x10, #12]
    STGS    x11, GS_VOCAB
    mov     x12, #(TOK_THINK_END & 0xFFFF)
    movk    x12, #(TOK_THINK_END >> 16), lsl #16
    cmp     x11, x12
    b.ls    Lg_unsup                    // chat-template ids must exist
    cmp     x11, #(1 << 20)
    b.hi    Lg_unsup
    LDGS    x12, GS_TOKN
    cmp     x12, x11
    b.hi    Lg_unsup                    // more tokens than embedding rows

    // ---- token string pointers, string hash ----
    LDGS    x9, GS_TOKP
    LDGS    x10, GS_TPTR
    LDGS    x11, GS_TOKN
    mov     x12, #0
1:  str     x9, [x10, x12, lsl #3]
    ldr     x13, [x9]
    add     x9, x9, #8
    add     x9, x9, x13
    add     x12, x12, #1
    cmp     x12, x11
    b.lo    1b
    mov     x21, #0
2:  LDGS    x9, GS_TPTR
    ldr     x0, [x9, x21, lsl #3]
    ldr     x1, [x0], #8
    mov     x2, #0
    mov     x3, #0
    bl      Lfind                       // duplicate piece: the later id wins (Python dict)
    LDGS    x9, GS_SH
    add     w10, w21, #1
    str     w10, [x9, x0, lsl #2]
    add     x21, x21, #1
    LDGS    x11, GS_TOKN
    cmp     x21, x11
    b.lo    2b

    // ---- byte-unicode tables (GPT-2 bytes_to_unicode) ----
    add     x9, x28, #GS_U2B
    mov     x10, #0
    mov     w11, #0x100
3:  strh    w11, [x9, x10, lsl #1]
    add     x10, x10, #1
    cmp     x10, #324
    b.lo    3b
    add     x10, x28, #GS_B2U
    mov     x11, #0                     // byte
    mov     x12, #256                   // next codepoint for unprintable bytes
4:  cmp     x11, #33
    b.lo    5f
    cmp     x11, #126
    b.ls    6f
    cmp     x11, #161
    b.lo    5f
    cmp     x11, #173
    b.eq    5f
6:  mov     x13, x11                    // printable: maps to itself
    b       7f
5:  mov     x13, x12
    add     x12, x12, #1
7:  strh    w13, [x10, x11, lsl #1]
    strh    w11, [x9, x13, lsl #1]
    add     x11, x11, #1
    cmp     x11, #256
    b.lo    4b

    // ---- decoded token bytes (pass 1: sizes) ----
    mov     x21, #0
    mov     x22, #0                     // total
Ltb1:
    LDGS    x9, GS_TOKN
    cmp     x21, x9
    b.hs    Ltb1_done
    bl      Lpiece                      // x0 = piece, x1 = len, w2 = type
    cmp     w2, #TT_NORMAL
    b.eq    1f
    cmp     w2, #TT_CONTROL
    b.eq    2f
    cmp     w2, #TT_USER
    b.eq    2f
    b       3f
1:  mov     x2, #0
    bl      Ldec
    tbnz    x0, #63, Lg_unsup
    add     x22, x22, x0
    b       3f
2:  add     x22, x22, x1
3:  add     x21, x21, #1
    b       Ltb1
Ltb1_done:
    lsr     x9, x22, #32
    cbnz    x9, Lg_unsup                // u32 offsets
    STGS    x22, GS_TB

    // ---- image layout ----
    LDGS    x9, GS_VOCAB
    add     x10, x9, #1
    lsl     x10, x10, #2
    mov     x11, #1088                  // b2t at 64 (u32[256]), offsets at 1088
    STGS    x11, GS_OOFFS
    add     x11, x11, x10
    ALIGN64 x11
    STGS    x11, GS_OBYTES
    add     x11, x11, x22
    ALIGN64 x11
    STGS    x11, GS_OHT
    add     x11, x11, #(1 << 23)        // 2^19 x 16 B
    add     x11, x11, #128              // tokenizer blob at 128
    STGS    x11, GS_OEMB
    LDGS    x12, GS_DIM
    add     x13, x12, x12, lsr #4       // rs(dim)
    madd    x11, x9, x13, x11
    ALIGN64 x11
    STGS    x11, GS_OLAY
    // K, M of q k v o gate up down
    LDGS    x14, GS_HID
    LDGS    x15, GS_HD
    LDGS    x16, GS_NH
    mul     x16, x16, x15               // q_dim
    LDGS    x17, GS_NKV
    mul     x17, x17, x15               // kv_dim
    add     x0, x28, #GS_MK
    add     x1, x28, #GS_MM
    stp     x12, x12, [x0]              // q, k: K = dim
    stp     x16, x17, [x1]              //       M = q_dim, kv_dim
    stp     x12, x16, [x0, #16]         // v: dim, o: q_dim
    stp     x17, x12, [x1, #16]         // v: kv_dim, o: dim
    stp     x12, x12, [x0, #32]         // gate, up: dim
    stp     x14, x14, [x1, #32]         //           hidden
    str     x14, [x0, #48]              // down: K = hidden
    str     x12, [x1, #48]              //       M = dim
    // in-layer offsets: 4 F32 norms back to back, then 7 matrices 64-aligned
    add     x2, x28, #GS_LOFF
    str     xzr, [x2]
    lsl     x9, x12, #2
    str     x9, [x2, #8]                // q_norm
    add     x9, x9, x15, lsl #2
    str     x9, [x2, #16]               // k_norm
    add     x9, x9, x15, lsl #2
    str     x9, [x2, #24]               // post_norm
    add     x9, x9, x12, lsl #2
    mov     x10, #0
1:  mov     x13, x9
    ALIGN64 x9
    cmp     x10, #1                     // k, v (fused q|k|v) and up (gate|up): no padding
    b.eq    2f
    cmp     x10, #2
    b.eq    2f
    cmp     x10, #5
    b.ne    3f
2:  cmp     x9, x13
    b.ne    Lg_unsup
3:  add     x13, x2, x10, lsl #3
    str     x9, [x13, #32]
    ldr     x13, [x0, x10, lsl #3]      // K
    ldr     x3, [x1, x10, lsl #3]       // M
    add     x13, x13, x13, lsr #4
    madd    x9, x3, x13, x9
    add     x10, x10, #1
    cmp     x10, #7
    b.lo    1b
    ALIGN64 x9
    STGS    x9, GS_STRIDE
    LDGS    x10, GS_NL
    LDGS    x11, GS_OLAY
    madd    x11, x9, x10, x11
    STGS    x11, GS_OFN
    add     x11, x11, x12, lsl #2
    ALIGN64 x11
    LDGS    x9, GS_TT
    ldr     x9, [x9, #16]               // output.weight
    mov     x10, #0
    cbz     x9, 4f
    mov     x10, x11
    LDGS    x9, GS_VOCAB
    add     x13, x12, x12, lsr #4
    madd    x11, x9, x13, x11
    ALIGN64 x11
4:  STGS    x10, GS_OHEAD
    STGS    x11, GS_ISZ
    mov     x0, x11
    bl      _model_anon
    cbz     x0, Lg_oom
    STGS    x0, GS_IMG
    mov     x27, x0                     // image

    // ---- tokenizer blob (at image + 128) ----
    add     x26, x27, #128
    mov     x9, #64
    mov     x10, #1088
    stp     x9, x10, [x26]
    LDGS    x9, GS_OBYTES
    LDGS    x10, GS_OHT
    stp     x9, x10, [x26, #16]
    LDGS    x24, GS_OBYTES
    add     x24, x26, x24               // token bytes
    add     x25, x26, #1088             // offsets
    mov     x21, #0
    mov     x22, #0                     // bytes written
Ltb2:
    LDGS    x9, GS_VOCAB
    cmp     x21, x9
    b.hs    Ltb2_done
    str     w22, [x25, x21, lsl #2]
    LDGS    x9, GS_TOKN
    cmp     x21, x9
    b.hs    3f                          // ids past the token list: empty
    bl      Lpiece
    cmp     w2, #TT_NORMAL
    b.eq    1f
    cmp     w2, #TT_CONTROL
    b.eq    2f
    cmp     w2, #TT_USER
    b.ne    3f
2:  add     x2, x24, x22                // CONTROL / USER_DEFINED: raw UTF-8
    add     x22, x22, x1
    mov     x9, #0
21: cmp     x9, x1
    b.hs    3f
    ldrb    w10, [x0, x9]
    strb    w10, [x2, x9]
    add     x9, x9, #1
    b       21b
1:  add     x2, x24, x22
    bl      Ldec
    add     x22, x22, x0
3:  add     x21, x21, #1
    b       Ltb2
Ltb2_done:
    str     w22, [x25, x21, lsl #2]
    // byte_to_tok[256]
    mov     x21, #0
Lb2t:
    add     x9, x28, #GS_B2U
    ldrh    w9, [x9, x21, lsl #1]
    sub     sp, sp, #16
    cmp     w9, #0x80
    b.hs    1f
    strb    w9, [sp]
    mov     x1, #1
    b       2f
1:  lsr     w10, w9, #6
    orr     w10, w10, #0xC0
    strb    w10, [sp]
    and     w10, w9, #0x3F
    orr     w10, w10, #0x80
    strb    w10, [sp, #1]
    mov     x1, #2
2:  mov     x0, sp
    mov     x2, #0
    mov     x3, #0
    bl      Lfind
    add     sp, sp, #16
    cbz     x1, Lg_unsup                // every byte needs a token
    sub     w1, w1, #1
    add     x9, x26, #64
    str     w1, [x9, x21, lsl #2]
    add     x21, x21, #1
    cmp     x21, #256
    b.lo    Lb2t
    // merge table: all slots empty (rank ~0), then insert in rank order
    LDGS    x23, GS_OHT
    add     x23, x26, x23
    mov     x9, #0
    mov     w10, #-1
1:  add     x11, x23, x9, lsl #4
    str     w10, [x11, #12]
    add     x9, x9, #1
    cmp     x9, #(1 << 19)
    b.lo    1b
    LDGS    x24, GS_MGP                 // cursor over the merge strings
    mov     x21, #0                     // rank
Lmerge:
    LDGS    x9, GS_MGN
    cmp     x21, x9
    b.hs    Lmerge_done
    ldr     x25, [x24], #8              // len
    mov     x22, x24                    // "a b"
    add     x24, x24, x25
    mov     x9, #0                      // exactly one space, as Python's a, b = m.split(" ")
    mov     x10, #-1
1:  cmp     x9, x25
    b.hs    2f
    ldrb    w11, [x22, x9]
    cmp     w11, #' '
    b.ne    11f
    tbz     x10, #63, Lg_unsup
    mov     x10, x9
11: add     x9, x9, #1
    b       1b
2:  tbnz    x10, #63, Lg_unsup
    mov     x26, x10                    // la
    mov     x0, x22
    mov     x1, x26
    mov     x2, #0
    mov     x3, #0
    bl      Lfind
    cbz     x1, Lg_unsup
    sub     w19, w1, #1                 // ia (x19 is free: the cursor is done)
    add     x0, x22, x26
    add     x0, x0, #1
    sub     x1, x25, x26
    sub     x1, x1, #1
    mov     x2, #0
    mov     x3, #0
    bl      Lfind
    cbz     x1, Lg_unsup
    sub     w20, w1, #1                 // ib
    mov     x0, x22
    mov     x1, x26
    add     x2, x22, x26
    add     x2, x2, #1
    sub     x3, x25, x26
    sub     x3, x3, #1
    bl      Lfind
    cbz     x1, Lg_unsup
    sub     w1, w1, #1                  // merged id
    orr     x9, x20, x19, lsl #32       // key (ia << 32) | ib
    mov     x10, #0x7C15
    movk    x10, #0x7F4A, lsl #16
    movk    x10, #0x79B9, lsl #32
    movk    x10, #0x9E37, lsl #48       // FIB_MULT
    mul     x10, x9, x10
    lsr     x10, x10, #45
3:  add     x11, x23, x10, lsl #4
    ldr     w12, [x11, #12]
    cmn     w12, #1
    b.eq    4f
    add     x10, x10, #1
    and     x10, x10, #0x7FFFF
    b       3b
4:  str     x9, [x11]
    stp     w1, w21, [x11, #8]
    add     x21, x21, #1
    b       Lmerge
Lmerge_done:
    add     x26, x27, #128

    // ---- tensors ----
    mov     x0, #0                      // token_embd: Q8_0 [vocab, dim]
    LDGS    x1, GS_DIM
    LDGS    x2, GS_VOCAB
    mov     w3, #GGML_Q8_0
    bl      Ltensor
    mov     x1, x0
    LDGS    x0, GS_OEMB
    add     x0, x27, x0
    LDGS    x2, GS_VOCAB
    LDGS    x3, GS_DIM
    bl      Lq8
    mov     x21, #0                     // layer
Llayer:
    LDGS    x9, GS_NL
    cmp     x21, x9
    b.hs    Llayer_done
    LDGS    x22, GS_STRIDE
    LDGS    x9, GS_OLAY
    madd    x22, x22, x21, x9
    add     x22, x27, x22               // layer base
    mov     x9, #NSUF
    mul     x23, x21, x9
    add     x23, x23, #3                // first slot of the layer
    mov     x24, #0                     // tensor 0..10
1:  cmp     x24, #4
    b.hs    2f
    LDGS    x1, GS_DIM                  // norms: dim, head_dim, head_dim, dim
    LDGS    x9, GS_HD
    sub     x10, x24, #1
    cmp     x10, #1
    csel    x1, x9, x1, ls
    mov     x25, x1
    add     x0, x23, x24
    mov     x2, #0
    mov     w3, #GGML_F32
    bl      Ltensor
    mov     x1, x0
    add     x9, x28, #GS_LOFF
    ldr     x0, [x9, x24, lsl #3]
    add     x0, x22, x0
    lsl     x2, x25, #2
    bl      Lcopy
    b       3f
2:  sub     x9, x24, #4
    add     x10, x28, #GS_MK
    ldr     x1, [x10, x9, lsl #3]       // K
    add     x10, x28, #GS_MM
    ldr     x2, [x10, x9, lsl #3]       // M
    add     x0, x23, x24
    mov     w3, #GGML_Q8_0
    bl      Ltensor
    mov     x1, x0
    add     x9, x28, #GS_LOFF
    ldr     x0, [x9, x24, lsl #3]
    add     x0, x22, x0
    sub     x9, x24, #4
    add     x10, x28, #GS_MM
    ldr     x2, [x10, x9, lsl #3]
    add     x10, x28, #GS_MK
    ldr     x3, [x10, x9, lsl #3]
    bl      Lq8
3:  add     x24, x24, #1
    cmp     x24, #NSUF
    b.lo    1b
    add     x21, x21, #1
    b       Llayer
Llayer_done:
    mov     x0, #1                      // output_norm
    LDGS    x1, GS_DIM
    mov     x2, #0
    mov     w3, #GGML_F32
    bl      Ltensor
    mov     x1, x0
    LDGS    x0, GS_OFN
    add     x0, x27, x0
    LDGS    x2, GS_DIM
    lsl     x2, x2, #2
    bl      Lcopy
    LDGS    x9, GS_OHEAD
    cbz     x9, 1f
    mov     x0, #2                      // output.weight: untied LM head
    LDGS    x1, GS_DIM
    LDGS    x2, GS_VOCAB
    mov     w3, #GGML_Q8_0
    bl      Ltensor
    mov     x1, x0
    LDGS    x0, GS_OHEAD
    add     x0, x27, x0
    LDGS    x2, GS_VOCAB
    LDGS    x3, GS_DIM
    bl      Lq8
1:
    // ---- header ----
    mov     w9, #0x5341                 // "ASML"
    movk    w9, #0x4C4D, lsl #16
    mov     w10, #2
    stp     w9, w10, [x27, #H_MAGIC]
    LDGS    x9, GS_DIM
    LDGS    x10, GS_HID
    stp     w9, w10, [x27, #H_DIM]
    LDGS    x9, GS_NL
    LDGS    x10, GS_NH
    stp     w9, w10, [x27, #H_NLAYERS]
    LDGS    x9, GS_NKV
    LDGS    x10, GS_HD
    stp     w9, w10, [x27, #H_NKV]
    LDGS    x9, GS_VOCAB
    LDGS    x10, GS_CTX
    mov     x11, #MAXSEQ_CAP
    cmp     x10, x11
    csel    x10, x11, x10, hi
    stp     w9, w10, [x27, #H_VOCAB]
    ldr     w9, [x28, #GS_EPS]
    ldr     w10, [x28, #GS_THETA]
    stp     w9, w10, [x27, #H_EPS]
    mov     w9, #(151645 & 0xFFFF)
    movk    w9, #(151645 >> 16), lsl #16
    mov     w10, #(151643 & 0xFFFF)
    movk    w10, #(151643 >> 16), lsl #16
    stp     w9, w10, [x27, #H_EOS1]
    mov     w9, #0x7FFFF
    LDGS    x11, GS_OHEAD
    cmp     x11, #0
    mov     w10, #(FLAG_QK_NORM | FLAG_FP16)
    mov     w11, #(FLAG_TIED_EMB | FLAG_QK_NORM | FLAG_FP16)
    csel    w10, w11, w10, eq
    stp     w9, w10, [x27, #H_HTMASK]
    mov     x9, #128
    LDGS    x10, GS_OEMB
    stp     x9, x10, [x27, #H_OFF_TOK]
    LDGS    x9, GS_OLAY
    LDGS    x10, GS_STRIDE
    stp     x9, x10, [x27, #H_OFF_LAYERS]
    LDGS    x9, GS_OFN
    LDGS    x10, GS_ISZ
    stp     x9, x10, [x27, #H_OFF_FNORM]
    LDGS    x9, GS_OHEAD
    str     x9, [x27, #H_OFF_LMHEAD]

    bl      Lfree_tmp
    mov     x0, x27
    LDGS    x1, GS_ISZ
    b       Lg_ret

// Lpiece: token x21 -> x0 = bytes, x1 = len, w2 = token type. Leaf.
Lpiece:
    LDGS    x9, GS_TPTR
    ldr     x0, [x9, x21, lsl #3]
    ldr     x1, [x0], #8
    LDGS    x9, GS_TTP
    ldr     w2, [x9, x21, lsl #2]
    ret

// Ldim_ok(x9): 0 < x9 <= x11, x9 % 32 == 0 (returns, or fails with -4)
Ldim_ok:
    cbz     x9, Lg_dim
    tst     x9, #31
    b.ne    Lg_dim
    cmp     x9, x11
    b.hi    Lg_dim
    ret

Lfree_tmp:
    stp     x29, x30, [sp, #-16]!
    LDGS    x0, GS_TMP
    cbz     x0, 1f
    LDGS    x1, GS_TMPSZ
    bl      _munmap
    STGS    xzr, GS_TMP
1:  ldp     x29, x30, [sp], #16
    ret

Lg_trunc:
    mov     x0, #-2
    b       Lg_err
Lg_ver:
    mov     x0, #-3
    b       Lg_err
Lg_dim:
    mov     x0, #-4
    b       Lg_err
Lg_oom:
    mov     x0, #-5
    b       Lg_err
Lg_range:
    mov     x0, #-7
    b       Lg_err
Lg_unsup:
    mov     x0, #-8
Lg_err:
    ADDR    x28, Lgs                    // reached from leaf helpers too
    LDGS    x9, GS_SP
    mov     sp, x9
    mov     x19, x0
    bl      Lfree_tmp
    mov     x0, x19
    mov     x1, #0
Lg_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

    .section __TEXT,__const
Lwidth:     .byte 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
// metadata keys (index = handler; 0..13 required)
Lkeys:
    .byte 20
    .ascii "general.architecture"
    .byte 20
    .ascii "tokenizer.ggml.model"
    .byte 21
    .ascii "tokenizer.ggml.tokens"
    .byte 25
    .ascii "tokenizer.ggml.token_type"
    .byte 21
    .ascii "tokenizer.ggml.merges"
    .byte 17
    .ascii "qwen3.block_count"
    .byte 20
    .ascii "qwen3.context_length"
    .byte 22
    .ascii "qwen3.embedding_length"
    .byte 25
    .ascii "qwen3.feed_forward_length"
    .byte 26
    .ascii "qwen3.attention.head_count"
    .byte 29
    .ascii "qwen3.attention.head_count_kv"
    .byte 26
    .ascii "qwen3.attention.key_length"
    .byte 38
    .ascii "qwen3.attention.layer_norm_rms_epsilon"
    .byte 20
    .ascii "qwen3.rope.freq_base"
    .byte 17
    .ascii "general.alignment"
    .byte 0
Ltop:
    .byte 17
    .ascii "token_embd.weight"
    .byte 18
    .ascii "output_norm.weight"
    .byte 13
    .ascii "output.weight"
    .byte 0
// per-layer tensors, in image order: in_norm, q_norm, k_norm, post_norm, q k v o gate up down
Lsuffix:
    .byte 16
    .ascii "attn_norm.weight"
    .byte 18
    .ascii "attn_q_norm.weight"
    .byte 18
    .ascii "attn_k_norm.weight"
    .byte 15
    .ascii "ffn_norm.weight"
    .byte 13
    .ascii "attn_q.weight"
    .byte 13
    .ascii "attn_k.weight"
    .byte 13
    .ascii "attn_v.weight"
    .byte 18
    .ascii "attn_output.weight"
    .byte 15
    .ascii "ffn_gate.weight"
    .byte 13
    .ascii "ffn_up.weight"
    .byte 15
    .ascii "ffn_down.weight"
    .byte 0
Lv_qwen3:
    .byte 5
    .ascii "qwen3"
Lv_gpt2:
    .byte 4
    .ascii "gpt2"

    .zerofill __DATA,__bss,Lgs,GS_SIZE,4
