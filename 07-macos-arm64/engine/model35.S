// ============================================================================
// model35.S — .asmbin v3 loader: Qwen3.5 (hybrid Gated DeltaNet + gated full
// attention, e.g. Qwen3.5-2B; layout in scripts/ASMBIN_V3.md, checks after
// shared/transformer.asm model_check under QWEN35).
//
//   _model_load_v3(base x0, file size x1, requested ctx x2) -> x0 = 0 | -2 | -4 | -5 | -6 | -7
//     (same codes as _model_load; called by it for version 3 after the mapping)
//
// 256-byte header (v1/v2 fields + layer table, DeltaNet geometry, rot_dim,
// flags2, chat ids, argmax limit) and a descriptor table: per layer
// {u32 type, u32 0, u64 slot[16]} (absolute file offsets). Type 0 = full
// attention (W_proj rows [q | k | v | gate]), type 1 = Gated DeltaNet
// (W_proj rows [qkv | z]); slots in forward35.S. The KV cache holds only the
// full-attention layers (index = their ordinal); every DeltaNet layer has a
// recurrent state [heads][128][128] and a conv history [3][conv channels].
// ============================================================================

#include "engine.h"

// v3 header fields beyond H_OFF_LMHEAD (= reserved 0 in v3)
#define H3_LTAB      128
#define H3_TMASK     136
#define H3_LKH       144
#define H3_LVH       148
#define H3_LKD       152
#define H3_LVD       156
#define H3_CONVK     160
#define H3_ROT       164
#define H3_FLAGS2    168
#define H3_T_EOT     176
#define H3_T_IMS     180
#define H3_T_IME     184
#define H3_T_THINK   188
#define H3_T_THINKE  192
#define H3_T_USER    196
#define H3_T_ASST    200
#define H3_T_NL      204
#define H3_T_NLNL    208
#define H3_ARGMAX    212
#define F2_OUT_GATE  1
#define F2_BAKED     2
#define DESC_BYTES   136
#define NSLOTS       12

// frame: [sp+16..] callee saves, [sp+96 ..] slot sizes [2][NSLOTS] u64
#define FR_SZ        96
#define FR_SIZE      (96 + 2 * NSLOTS * 8)

    .text

// Lanon35(bytes x0) -> x0 ptr (zeroed) or 0
.macro ALLOC3 field, bytes
    mov     x0, \bytes
    bl      _model_anon
    cbz     x0, L3_oom
    str     x0, [x19, #\field]
.endm

.macro INFILE3 base, len
    adds    x9, \base, \len
    b.cs    L3_erange
    cmp     x9, x21
    b.hi    L3_erange
.endm

// u32 header field -> g_m field (64-bit)
.macro HDR32 hoff, field
    ldr     w9, [x22, #\hoff]
    str     x9, [x19, #\field]
.endm

FUNC(model_load_v3)
    sub     sp, sp, #FR_SIZE
    stp     x29, x30, [sp]
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    GM      x19
    mov     x22, x0
    mov     x21, x1
    mov     x27, x2
    cmp     x21, #256
    b.lo    L3_eshort
    ldr     x9, [x22, #H_FILESIZE]
    cmp     x9, x21
    b.hi    L3_eshort

    // ---- header ----
    mov     x9, #1
    str     x9, [x19, #M_FP16]
    str     x9, [x19, #M_ARCH35]
    HDR32   H_DIM, M_DIM
    HDR32   H_HIDDEN, M_HID
    HDR32   H_NLAYERS, M_NL
    HDR32   H_NHEADS, M_NH
    HDR32   H_NKV, M_NKV
    HDR32   H_HEADDIM, M_HD
    HDR32   H_VOCAB, M_VOCAB
    HDR32   H_MAXSEQ, M_MAXSEQ
    ldr     w9, [x22, #H_EPS]
    str     w9, [x19, #M_EPS]
    ldr     w9, [x22, #H_THETA]
    str     w9, [x19, #M_THETA]
    HDR32   H_EOS1, M_EOS1
    HDR32   H_EOS2, M_EOS2
    HDR32   H_HTMASK, M_HTMASK
    HDR32   H3_T_EOT, M_T_EOT
    HDR32   H3_T_IMS, M_T_IMS
    HDR32   H3_T_IME, M_T_IME
    HDR32   H3_T_THINK, M_T_THINK
    HDR32   H3_T_THINKE, M_T_THINKE
    HDR32   H3_T_USER, M_T_USER
    HDR32   H3_T_ASST, M_T_ASST
    HDR32   H3_T_NL, M_T_NL
    HDR32   H3_T_NLNL, M_T_NLNL
    HDR32   H3_ARGMAX, M_NPICK
    HDR32   H3_ARGMAX, M_SPEC_END
    str     xzr, [x19, #M_Q4G]
    str     xzr, [x19, #M_Q4T]
    str     xzr, [x19, #M_Q4E]
    str     xzr, [x19, #M_LSTRIDE]

    // ---- supported variant ----
    ldr     w9, [x22, #H_FLAGS]
    cmp     w9, #(FLAG_TIED_EMB | FLAG_QK_NORM | FLAG_FP16)
    b.ne    L3_eunsup                   // tied Q8_0 (fp16 scales), QK-norm, nothing else
    ldr     x9, [x22, #H_OFF_LMHEAD]
    cbnz    x9, L3_eunsup
    ldr     w9, [x22, #H3_FLAGS2]
    tst     w9, #~(F2_OUT_GATE | F2_BAKED)
    b.ne    L3_eunsup
    tst     w9, #F2_BAKED
    b.eq    L3_eunsup                   // norms must carry the baked 1+w
    ldr     x9, [x19, #M_HTMASK]
    mov     x10, #0x7FFFF
    cmp     x9, x10
    b.ne    L3_eunsup
    // chat ids and the argmax limit inside the vocabulary; ids < limit
    ldr     x10, [x19, #M_VOCAB]
    ldr     x11, [x19, #M_NPICK]
    cbz     x11, L3_eunsup
    cmp     x11, x10
    b.hi    L3_eunsup
    mov     x12, #M_T_EOT
1:  ldr     x13, [x19, x12]
    cmp     x13, x11
    b.hs    L3_eunsup
    add     x12, x12, #8
    cmp     x12, #(M_T_THINKE + 8)
    b.lo    1b
    ldr     x13, [x19, #M_EOS1]
    cmp     x13, x11
    b.hs    L3_eunsup
    ldr     x13, [x19, #M_EOS2]
    cmp     x13, x11
    b.hs    L3_eunsup

    // ---- dimensions ----
    ldr     x23, [x19, #M_DIM]
    ldr     x24, [x19, #M_HID]
    ldr     x25, [x19, #M_HD]
    ldr     x9, [x19, #M_NH]
    ldr     x10, [x19, #M_NKV]
    ldr     x11, [x19, #M_NL]
    cbz     x23, L3_edim
    cbz     x24, L3_edim
    cbz     x25, L3_edim
    cbz     x9, L3_edim
    cbz     x10, L3_edim
    cbz     x11, L3_edim
    cmp     x11, #255
    b.hi    L3_edim
    orr     x11, x23, x24
    orr     x11, x11, x25
    tst     x11, #31
    b.ne    L3_edim
    udiv    x11, x9, x10
    msub    x11, x11, x10, x9
    cbnz    x11, L3_edim
    mul     x12, x9, x25                // qdim
    mul     x13, x10, x25               // kvdim
    str     x12, [x19, #M_QDIM]
    str     x13, [x19, #M_KVDIM]
    mov     x11, #16384
    cmp     x23, x11
    b.hi    L3_edim
    cmp     x24, x11
    b.hi    L3_edim
    cmp     x12, x11
    b.hi    L3_edim
    ldr     w9, [x22, #H3_FLAGS2]       // output gate: q_dim rows after v
    tst     w9, #F2_OUT_GATE
    csel    x9, x12, xzr, ne
    str     x9, [x19, #M_GATE]
    ldr     w9, [x22, #H3_ROT]          // rot_dim: 0 = head_dim; a multiple of 16
    cmp     w9, #0
    csel    x9, x25, x9, eq
    cmp     x9, x25
    b.hi    L3_eunsup
    tst     x9, #15
    b.ne    L3_eunsup
    str     x9, [x19, #M_ROT]
    // DeltaNet: Hk == Hv in 1..32, Dk == Dv == 128, conv kernel 4
    ldr     w9, [x22, #H3_LKH]
    ldr     w10, [x22, #H3_LVH]
    cmp     w9, w10
    b.ne    L3_eunsup
    cbz     w9, L3_eunsup
    cmp     w9, #32
    b.hi    L3_eunsup
    ldr     w10, [x22, #H3_LKD]
    cmp     w10, #128
    b.ne    L3_eunsup
    ldr     w10, [x22, #H3_LVD]
    cmp     w10, #128
    b.ne    L3_eunsup
    ldr     w10, [x22, #H3_CONVK]
    cmp     w10, #4
    b.ne    L3_eunsup
    str     x9, [x19, #M_LINH]
    mov     x10, #128
    str     x10, [x19, #M_LIND]
    lsl     x10, x9, #7                 // value dim = H * 128
    str     x10, [x19, #M_VALD]
    add     x11, x10, x10, lsl #1       // conv channels = 3 * value dim
    str     x11, [x19, #M_CONVD]
    cmp     x11, #16384
    b.hi    L3_eunsup                   // W_proj K is dim, but keep M bounded

    // ---- tokenizer tables inside the file (as model.S) ----
    ldr     x16, [x22, #H_OFF_TOK]
    mov     x17, #32
    INFILE3 x16, x17
    add     x15, x22, x16
    ldr     x10, [x15]
    adds    x10, x10, x16
    b.cs    L3_erange
    mov     x17, #1024
    INFILE3 x10, x17
    ldr     x10, [x15, #8]
    adds    x10, x10, x16
    b.cs    L3_erange
    ldr     x17, [x19, #M_VOCAB]
    add     x17, x17, #1
    lsl     x17, x17, #2
    INFILE3 x10, x17
    add     x11, x22, x10
    ldr     x17, [x19, #M_VOCAB]
    ldr     w17, [x11, x17, lsl #2]
    ldr     x10, [x15, #16]
    adds    x10, x10, x16
    b.cs    L3_erange
    INFILE3 x10, x17
    ldr     x10, [x15, #24]
    adds    x10, x10, x16
    b.cs    L3_erange
    mov     x17, #(1 << 23)
    INFILE3 x10, x17
    add     x9, x22, x16
    str     x9, [x19, #M_TOK]
    ldp     x10, x11, [x9]
    add     x10, x9, x10
    add     x11, x9, x11
    str     x10, [x19, #M_B2T]
    str     x11, [x19, #M_TOFFS]
    ldp     x10, x11, [x9, #16]
    add     x10, x9, x10
    add     x11, x9, x11
    str     x10, [x19, #M_TBYTES]
    str     x11, [x19, #M_HT]

    // ---- embedding (tied head), final norm ----
    add     x14, x23, x23, lsr #4       // rs(dim)
    str     x14, [x19, #M_EMB_RS]
    ldr     x10, [x22, #H_OFF_EMBED]
    ldr     x11, [x19, #M_VOCAB]
    mul     x12, x11, x14
    INFILE3 x10, x12
    add     x9, x22, x10
    str     x9, [x19, #M_EMB]
    str     x9, [x19, #M_HEAD]
    ldr     x10, [x22, #H_OFF_FNORM]
    lsl     x12, x23, #2
    INFILE3 x10, x12
    add     x9, x22, x10
    str     x9, [x19, #M_FNORM]
    ldr     x9, [x22, #H_OFF_LAYERS]
    add     x9, x22, x9
    str     x9, [x19, #M_LAYERS]        // (unused: the table has every tensor)

    // ---- slot sizes [type][slot] ----
    add     x26, sp, #FR_SZ
    mov     x9, #0
1:  str     xzr, [x26, x9, lsl #3]
    add     x9, x9, #1
    cmp     x9, #(2 * NSLOTS)
    b.lo    1b
    ldr     x12, [x19, #M_QDIM]
    ldr     x13, [x19, #M_KVDIM]
    lsl     x9, x23, #2                 // norms: dim f32
    str     x9, [x26, #0]
    str     x9, [x26, #8]
    str     x9, [x26, #(NSLOTS * 8)]
    str     x9, [x26, #(NSLOTS * 8 + 8)]
    add     x9, x12, x13, lsl #1        // full W_proj: q + 2 kv + gate rows
    ldr     x10, [x19, #M_GATE]
    add     x9, x9, x10
    mul     x9, x9, x14
    str     x9, [x26, #16]
    add     x10, x12, x12, lsr #4       // W_out (o_proj): dim rows x rs(qdim)
    mul     x9, x23, x10
    str     x9, [x26, #24]
    lsl     x9, x24, #1                 // gate|up: 2 hid rows x rs(dim)
    mul     x9, x9, x14
    str     x9, [x26, #32]
    str     x9, [x26, #(NSLOTS * 8 + 32)]
    add     x10, x24, x24, lsr #4       // down: dim rows x rs(hid)
    mul     x9, x23, x10
    str     x9, [x26, #40]
    str     x9, [x26, #(NSLOTS * 8 + 40)]
    lsl     x9, x25, #2                 // q_norm, k_norm: head_dim f32
    str     x9, [x26, #48]
    str     x9, [x26, #56]
    ldr     x10, [x19, #M_CONVD]        // DeltaNet W_proj: conv + value rows
    ldr     x11, [x19, #M_VALD]
    add     x9, x10, x11
    mul     x9, x9, x14
    str     x9, [x26, #(NSLOTS * 8 + 16)]
    add     x9, x11, x11, lsr #4        // out_proj: dim rows x rs(vald)
    mul     x9, x23, x9
    str     x9, [x26, #(NSLOTS * 8 + 24)]
    lsl     x9, x10, #4                 // conv_w [4][convd] f32
    str     x9, [x26, #(NSLOTS * 8 + 48)]
    ldr     x10, [x19, #M_LINH]
    lsl     x9, x10, #2                 // negExpA, dt_bias [H] f32
    str     x9, [x26, #(NSLOTS * 8 + 56)]
    str     x9, [x26, #(NSLOTS * 8 + 64)]
    mov     x9, #(128 * 4)              // gnorm_w [128] f32
    str     x9, [x26, #(NSLOTS * 8 + 72)]
    mul     x9, x10, x23                // W_b, W_a [H][dim] f32
    lsl     x9, x9, #2
    str     x9, [x26, #(NSLOTS * 8 + 80)]
    str     x9, [x26, #(NSLOTS * 8 + 88)]

    // ---- descriptor table: in the file, types match the mask, slots in the file ----
    ldr     x16, [x22, #H3_LTAB]
    ldr     x9, [x19, #M_NL]
    mov     x10, #DESC_BYTES
    mul     x17, x9, x10
    tst     x16, #7
    b.ne    L3_erange
    INFILE3 x16, x17
    add     x9, x22, x16
    str     x9, [x19, #M_LTAB]
    mov     x20, #0                     // layer
    mov     x28, #0                     // full-attention layers
    ldr     x15, [x22, #H3_TMASK]
2:  ldr     x9, [x19, #M_NL]
    cmp     x20, x9
    b.hs    5f
    ldr     x10, [x19, #M_LTAB]
    mov     x11, #DESC_BYTES
    madd    x10, x20, x11, x10          // entry
    ldr     w11, [x10]
    cmp     w11, #1
    b.hi    L3_eunsup                   // unknown layer type
    lsr     x12, x15, x20
    and     x12, x12, #1
    cmp     x12, x11
    b.ne    L3_eunsup                   // type disagrees with layer_type_mask
    cmp     w11, #0
    cinc    x28, x28, eq
    mov     x12, #(NSLOTS * 8)
    mul     x12, x11, x12
    add     x12, x26, x12               // sizes of this type
    mov     x13, #0                     // slot
3:  ldr     x17, [x12, x13, lsl #3]
    cbz     x17, 4f
    add     x9, x10, #8
    ldr     x16, [x9, x13, lsl #3]
    cbz     x16, L3_erange
    tst     x16, #3
    b.ne    L3_erange
    INFILE3 x16, x17
4:  add     x13, x13, #1
    cmp     x13, #NSLOTS
    b.lo    3b
    add     x20, x20, #1
    b       2b
5:
    // ---- context length ----
    ldr     x9, [x19, #M_MAXSEQ]
    cbz     x9, L3_edim
    cmp     x27, #0
    csel    x27, x9, x27, eq
    cmp     x27, x9
    csel    x27, x9, x27, hi
    str     x27, [x19, #M_CTX]

    // ---- buffers ----
    lsl     x20, x23, #2
    ALLOC3  M_X, x20
    ALLOC3  M_XB, x20
    ldr     x9, [x19, #M_QDIM]
    ldr     x10, [x19, #M_VALD]
    cmp     x9, x10
    csel    x9, x9, x10, hi
    cmp     x9, x23
    csel    x9, x9, x23, hi
    lsl     x20, x9, #2
    ALLOC3  M_XB2, x20                  // max(qdim, vald, dim)
    ALLOC3  M_ATT, x20                  // attention out / gated-norm out
    // projection outputs: max(q+2kv+gate, convd+vald, 2 hid) f32
    ldr     x9, [x19, #M_QDIM]
    ldr     x10, [x19, #M_KVDIM]
    add     x9, x9, x10, lsl #1
    ldr     x10, [x19, #M_GATE]
    add     x9, x9, x10
    ldr     x10, [x19, #M_CONVD]
    ldr     x11, [x19, #M_VALD]
    add     x10, x10, x11
    cmp     x9, x10
    csel    x9, x9, x10, hi
    lsl     x10, x24, #1
    cmp     x9, x10
    csel    x9, x9, x10, hi
    lsl     x20, x9, #2
    ALLOC3  M_P, x20
    ldr     x9, [x19, #M_P]             // q | k | v | gate views of M_P
    str     x9, [x19, #M_Q]
    ldr     x10, [x19, #M_QDIM]
    add     x9, x9, x10, lsl #2
    str     x9, [x19, #M_K]
    ldr     x10, [x19, #M_KVDIM]
    add     x9, x9, x10, lsl #2
    str     x9, [x19, #M_V]
    ldr     x9, [x19, #M_P]             // gate | up views (MLP)
    str     x9, [x19, #M_HB]
    add     x9, x9, x24, lsl #2
    str     x9, [x19, #M_HB2]
    ldr     x20, [x19, #M_VOCAB]
    lsl     x20, x20, #2
    ALLOC3  M_LOGITS, x20
    ldr     x9, [x19, #M_NH]
    mul     x20, x9, x27
    lsl     x20, x20, #2
    ALLOC3  M_SCORES, x20
    ldr     x9, [x19, #M_ROT]
    lsl     x20, x9, #2                 // (rot/2) f64
    ALLOC3  M_INVF, x20
    ldr     x9, [x19, #M_ROT]
    lsl     x20, x9, #1                 // (rot/2) f32
    ALLOC3  M_COS, x20
    ALLOC3  M_SIN, x20
    mov     x20, #1024
    ALLOC3  M_AB, x20
    ldr     x20, [x19, #M_CONVD]
    lsl     x20, x20, #2
    ALLOC3  M_ONES, x20
    ldr     x9, [x19, #M_ONES]
    ldr     x10, [x19, #M_CONVD]
    fmov    s0, #1.0
6:  str     s0, [x9], #4
    subs    x10, x10, #1
    b.ne    6b
    // KV cache: full-attention layers only, [ord][kv_head][ctx][hd] f32
    mul     x9, x27, x25
    lsl     x9, x9, #2
    str     x9, [x19, #M_KV_HBYTES]
    ldr     x10, [x19, #M_NKV]
    mul     x9, x9, x10
    str     x9, [x19, #M_KV_LBYTES]
    cmp     x28, #1
    csinc   x10, x28, xzr, hs           // at least one layer's worth
    mul     x20, x9, x10
    ALLOC3  M_KC, x20
    ALLOC3  M_VC, x20
    // DeltaNet state + conv history (one block, zeroed at pos 0)
    ldr     x9, [x19, #M_NL]
    sub     x9, x9, x28                 // DeltaNet layers
    ldr     x10, [x19, #M_LINH]
    mul     x10, x9, x10
    lsl     x10, x10, #16               // * 128*128*4
    ldr     x11, [x19, #M_CONVD]
    mul     x11, x11, x9
    mov     x12, #12
    mul     x11, x11, x12               // * 3 rows * 4 B
    add     x20, x10, x11
    add     x20, x20, #64
    str     x20, [x19, #M_DNZ]
    str     x10, [sp, #FR_SZ]           // (slot table no longer needed)
    ALLOC3  M_DNS, x20
    ldr     x10, [sp, #FR_SZ]
    add     x9, x0, x10
    str     x9, [x19, #M_DNC]
    // --gpu (engine/forward35_gpu.S): attention partials of one token
    // [n_heads][GPU_NP][head_dim + 2], cos/sin rows pos & 1, M_TOKS slots
    ADDR    x9, _g_use_gpu
    ldr     x9, [x9]
    cbz     x9, 7f
    add     x9, x25, #2
    ldr     x10, [x19, #M_NH]
    mul     x9, x9, x10
    mov     x10, #(GPU_NP * 4)
    mul     x20, x9, x10
    ALLOC3  M_APART, x20
    ldr     x9, [x19, #M_ROT]
    lsl     x20, x9, #2                 // 2 rows of rot/2 f32
    ALLOC3  M_BCOS, x20
    ALLOC3  M_BSIN, x20
    mov     x20, #16
    ALLOC3  M_TOKS, x20
7:

    // ---- constants ----
    ucvtf   s0, x25
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    str     s0, [x19, #M_SCALE]
    mov     x9, #128                    // q scale = (float)(1 / sqrt(128)), f64 math
    ucvtf   d0, x9
    fsqrt   d0, d0
    fmov    d1, #1.0
    fdiv    d0, d1, d0
    fcvt    s0, d0
    str     s0, [x19, #M_DNQS]
    ldr     x0, [x19, #M_INVF]
    ldr     x1, [x19, #M_ROT]
    ldr     s0, [x19, #M_THETA]
    bl      _init_rope_freqs
    mov     x0, #1
    bl      _matmul_set_fp16
    mov     x0, #0
    bl      _matmul_set_wq4
    mov     x0, #0
    b       L3_ret

L3_eshort:
    mov     x0, #-2
    b       L3_ret
L3_edim:
    mov     x0, #-4
    b       L3_ret
L3_eunsup:
    mov     x0, #-6
    b       L3_ret
L3_erange:
    mov     x0, #-7
    b       L3_ret
L3_oom:
    mov     x0, #-5
L3_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp]
    add     sp, sp, #FR_SIZE
    ret
