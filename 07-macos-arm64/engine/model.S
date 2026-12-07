// ============================================================================
// model.S — .asmbin v1/v2/v4 loader (Qwen3; Q8_0, or Q4_0 / Q4_K in v4),
// buffers and KV cache.
//
//   _model_load(const char *path, u64 ctx_len /* 0 = header max_seq_len */)
//       -> x0 = 0 ok | -1 open | -2 short/truncated | -3 not ASML v1/v2/v4
//                    | -4 bad dims | -5 out of memory
//                    | -6 unsupported variant (unknown flags, no QK-norm,
//                         tied flag != (lm_head offset == 0), merge table not
//                         2^19 slots, small vocab; v4: no fp16 scales, no Q4
//                         flag, Q4_K without Q4 layers, q|k|v or gate|up only
//                         partly Q4, Q4 K not a multiple of 64 / 256, Q4
//                         embedding with an untied head)
// v4 rules follow shared/transformer.asm model_init / model_check (x86).
//                    | -7 a tensor or tokenizer table lies outside the file
//                    | -8 GGUF that gguf.S does not convert (see there)
// A version 3 file (Qwen3.5: hybrid Gated DeltaNet + gated attention) is
// loaded by _model_load_v3 (model35.S) after the mapping.
// A GGUF file (magic "GGUF") is first converted by _gguf_image into the
// .asmbin v2 image that tests/gguf_to_asmbin.py writes; that image (an
// anonymous mapping) then replaces the file mapping in M_MM / M_SIZE.
// Weights are mmap'd read-only and used in place. Activation buffers and the
// KV cache are anonymous mappings (zero, committed lazily as they are touched).
// libSystem only: open / lseek / mmap / close (Darwin syscall numbers are not ABI).
// ============================================================================

#include "engine.h"

#define PROT_READ   1
#define PROT_RW     3
#define MAP_PRIVATE 2
#define MAP_ANONPRV 0x1002

    .text

// Lanon(bytes x0) -> x0 ptr or 0. Clobbers caller-saved regs (libSystem call).
// --gpu: the block is also wrapped as an MTLBuffer (16 KiB pages, no copy).
    .globl _model_anon
_model_anon:                            // also used by gguf.S for the image
Lanon:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    mov     x9, #16383
    add     x1, x0, x9
    and     x1, x1, #~16383
    str     x1, [sp, #16]
    mov     x0, #0
    mov     x2, #PROT_RW
    mov     x3, #MAP_ANONPRV
    mov     x4, #-1
    mov     x5, #0
    bl      _mmap
    cmn     x0, #1
    csel    x0, xzr, x0, eq
    cbz     x0, 1f
    ADDR    x9, _g_use_gpu
    ldr     x9, [x9]
    cbz     x9, 1f
    str     x0, [sp, #24]
    ldr     x1, [sp, #16]
    bl      _gpu_wrap
    cmp     x0, #0
    ldr     x0, [sp, #24]
    csel    x0, x0, xzr, eq
1:  ldp     x29, x30, [sp], #32
    ret

// row stride of a Q8_0 matrix with K columns: K + K/16 (fp16) or K + K/8 (fp32)
.macro RSTRIDE dst, k, fp16
    cmp     \fp16, #0
    lsr     x16, \k, #4
    lsr     x17, \k, #3
    csel    x16, x16, x17, ne
    add     \dst, \k, x16
.endm

// ALLOC field, bytes_reg : g_m.field = Lanon(bytes) or fail
.macro ALLOC field, bytes
    mov     x0, \bytes
    bl      Lanon
    cbz     x0, Lload_oom
    str     x0, [x19, #\field]
.endm

FUNC(model_load)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    GM      x19
    mov     x27, x1                     // requested ctx

    mov     x1, #0                      // O_RDONLY
    bl      _open
    tbnz    w0, #31, Lload_eopen
    mov     x20, x0
    mov     x1, #0
    mov     x2, #2                      // SEEK_END
    bl      _lseek
    mov     x21, x0                     // size
    cmp     x21, #128
    b.lo    Lload_eshort_fd
    mov     x0, #0
    mov     x1, x21
    mov     x2, #PROT_READ
    mov     x3, #MAP_PRIVATE
    mov     x4, x20
    mov     x5, #0
    bl      _mmap
    mov     x22, x0
    mov     x0, x20
    bl      _close
    cmn     x22, #1
    b.eq    Lload_oom
    // GGUF (M5.5): convert to an in-memory .asmbin v2 image (gguf.S), drop the
    // file mapping, and load the image as if it had been read from disk.
    ldr     w9, [x22]
    mov     w10, #0x4747                // "GGUF"
    movk    w10, #0x4655, lsl #16
    cmp     w9, w10
    b.ne    2f
    mov     x0, x22
    mov     x1, x21
    bl      _gguf_image
    mov     x23, x0
    mov     x24, x1
    mov     x0, x22
    mov     x1, x21
    bl      _munmap
    mov     x0, x23
    tbnz    x0, #63, Lload_ret          // -2 / -3 / -4 / -5 / -7 / -8
    mov     x22, x23
    mov     x21, x24
    str     x22, [x19, #M_MM]
    str     x21, [x19, #M_SIZE]
    b       1f                          // the image is an Lanon block: already wrapped for --gpu
2:  str     x22, [x19, #M_MM]
    str     x21, [x19, #M_SIZE]
    ADDR    x9, _g_use_gpu              // --gpu: weights as one no-copy MTLBuffer
    ldr     x9, [x9]
    cbz     x9, 1f
    mov     x0, x22
    mov     x1, x21
    bl      _gpu_wrap
    cbnz    x0, Lload_oom
1:

    // ---- Qwen3 chat-template ids (v3 files override them) ----
    mov     x0, x19
    bl      _model_qwen3_ids
    // ---- header ----
    ldr     w9, [x22, #H_MAGIC]
    mov     w10, #0x5341                // "ASML"
    movk    w10, #0x4C4D, lsl #16
    cmp     w9, w10
    b.ne    Lload_ever
    ldr     w9, [x22, #H_VERSION]
    cmp     w9, #3
    b.ne    3f
    mov     x0, x22                     // v3: Qwen3.5 (model35.S)
    mov     x1, x21
    mov     x2, x27
    bl      _model_load_v3
    b       Lload_ret
3:  cmp     w9, #4
    b.eq    2f                          // v4 (Q4): flags checked below
    sub     w10, w9, #1
    cmp     w10, #1
    b.hi    Lload_ever                  // version must be 1, 2 or 4
2:
    ldr     x10, [x22, #H_FILESIZE]
    cmp     x10, x21
    b.hi    Lload_eshort
    // fp16 scales if (flags & 4) or version >= 2
    ldr     w12, [x22, #H_FLAGS]
    and     w12, w12, #4
    cmp     w12, #0
    cset    x12, ne
    cmp     w9, #2
    cset    x13, hs
    orr     x11, x12, x13
    str     x11, [x19, #M_FP16]

    ldr     w9, [x22, #H_DIM]
    str     x9, [x19, #M_DIM]
    ldr     w9, [x22, #H_HIDDEN]
    str     x9, [x19, #M_HID]
    ldr     w9, [x22, #H_NLAYERS]
    str     x9, [x19, #M_NL]
    ldr     w9, [x22, #H_NHEADS]
    str     x9, [x19, #M_NH]
    ldr     w9, [x22, #H_NKV]
    str     x9, [x19, #M_NKV]
    ldr     w9, [x22, #H_HEADDIM]
    str     x9, [x19, #M_HD]
    ldr     w9, [x22, #H_VOCAB]
    str     x9, [x19, #M_VOCAB]
    str     x9, [x19, #M_NPICK]
    ldr     w9, [x22, #H_MAXSEQ]
    str     x9, [x19, #M_MAXSEQ]
    ldr     w9, [x22, #H_EPS]
    str     w9, [x19, #M_EPS]
    ldr     w9, [x22, #H_THETA]
    str     w9, [x19, #M_THETA]
    ldr     w9, [x22, #H_EOS1]
    str     x9, [x19, #M_EOS1]
    ldr     w9, [x22, #H_EOS2]
    str     x9, [x19, #M_EOS2]
    ldr     w9, [x22, #H_HTMASK]
    str     x9, [x19, #M_HTMASK]

    // ---- supported variant: Qwen3, tied Q8_0 embedding, QK-norm, 2^19 merges ----
    ldr     w9, [x22, #H_FLAGS]
    tst     w9, #~(FLAG_TIED_EMB | FLAG_QK_NORM | FLAG_FP16 | FLAG_Q4_LAYERS | FLAG_Q4_EMBED | FLAG_Q4K)
    b.ne    Lload_eunsup                // unknown flag bits
    // ---- Q4 (v4 only): M_Q4G groups, M_Q4T type, M_Q4E embedding ----
    str     xzr, [x19, #M_Q4G]
    str     xzr, [x19, #M_Q4T]
    str     xzr, [x19, #M_Q4E]
    ldr     w10, [x22, #H_VERSION]
    cmp     w10, #4
    b.eq    3f
    tst     w9, #(FLAG_Q4_LAYERS | FLAG_Q4_EMBED | FLAG_Q4K)
    b.ne    Lload_eunsup                // Q4 flags need v4
    b       4f
3:  tst     w9, #FLAG_FP16
    b.eq    Lload_eunsup                // Q4 always uses fp16 block scales
    tst     w9, #(FLAG_Q4_LAYERS | FLAG_Q4_EMBED)
    b.eq    Lload_eunsup                // v4 without any Q4 tensor
    mov     x10, #1                     // Q4_0
    tst     w9, #FLAG_Q4K
    b.eq    5f
    tst     w9, #FLAG_Q4_LAYERS
    b.eq    Lload_eunsup                // Q4_K with no Q4 layers
    mov     x10, #2                     // Q4_K
5:  str     x10, [x19, #M_Q4T]
    tst     w9, #FLAG_Q4_EMBED
    cset    x10, ne
    str     x10, [x19, #M_Q4E]
    tst     w9, #FLAG_Q4_LAYERS
    b.eq    4f
    ldr     w11, [x22, #H_Q4MASK]
    ands    w11, w11, #0x7F
    mov     w12, #0x7F
    csel    w11, w12, w11, eq           // 0 = all seven
    mov     x13, #0                     // groups
    and     w12, w11, #0x07             // q|k|v: all or none
    cbz     w12, 6f
    cmp     w12, #0x07
    b.ne    Lload_eunsup
    orr     x13, x13, #Q4G_QKV
6:  tst     w11, #0x08
    b.eq    7f
    orr     x13, x13, #Q4G_O
7:  and     w12, w11, #0x30             // gate|up: all or none
    cbz     w12, 8f
    cmp     w12, #0x30
    b.ne    Lload_eunsup
    orr     x13, x13, #Q4G_GU
8:  tst     w11, #0x40
    b.eq    9f
    orr     x13, x13, #Q4G_DOWN
9:  str     x13, [x19, #M_Q4G]
4:  tst     w9, #FLAG_QK_NORM
    b.eq    Lload_eunsup
    tst     w9, #FLAG_Q4_EMBED
    b.eq    1f
    tst     w9, #FLAG_TIED_EMB
    b.eq    Lload_eunsup                // a Q4 embedding needs a tied head
1:  and     w10, w9, #FLAG_TIED_EMB     // tied <=> no separate lm_head (Qwen3-8B: untied)
    ldr     x9, [x22, #H_OFF_LMHEAD]
    cmp     x9, #0
    cset    w11, eq
    cmp     w10, w11
    b.ne    Lload_eunsup
    ldr     x9, [x19, #M_HTMASK]
    mov     x10, #0x7FFFF
    cmp     x9, x10
    b.ne    Lload_eunsup                // tok_encode probing assumes 2^19 slots
    ldr     x9, [x19, #M_VOCAB]
    mov     x10, #(TOK_THINK_END & 0xFFFF)
    movk    x10, #(TOK_THINK_END >> 16), lsl #16
    cmp     x9, x10
    b.ls    Lload_eunsup                // chat-template ids must exist
    ldr     x9, [x19, #M_NL]
    cbz     x9, Lload_edim

    // ---- dimension checks ----
    ldr     x23, [x19, #M_DIM]
    ldr     x24, [x19, #M_HID]
    ldr     x25, [x19, #M_HD]
    ldr     x9, [x19, #M_NH]
    ldr     x10, [x19, #M_NKV]
    cbz     x23, Lload_edim
    cbz     x24, Lload_edim
    cbz     x25, Lload_edim
    cbz     x9, Lload_edim
    cbz     x10, Lload_edim
    orr     x11, x23, x24
    orr     x11, x11, x25
    tst     x11, #31
    b.ne    Lload_edim
    udiv    x11, x9, x10
    msub    x11, x11, x10, x9
    cbnz    x11, Lload_edim             // n_heads % n_kv
    mul     x12, x9, x25                // qdim
    mul     x13, x10, x25               // kvdim
    str     x12, [x19, #M_QDIM]
    str     x13, [x19, #M_KVDIM]
    mov     x11, #16384
    cmp     x23, x11
    b.hi    Lload_edim
    cmp     x24, x11
    b.hi    Lload_edim
    cmp     x12, x11
    b.hi    Lload_edim

    // ---- Q4: K of every Q4 tensor a multiple of 64 (Q4_0) / 256 (Q4_K) ----
    ldr     x9, [x19, #M_Q4G]
    ldr     x10, [x19, #M_Q4T]
    cmp     x10, #2
    mov     x11, #63
    mov     x16, #255
    csel    x11, x16, x11, eq
    mov     x16, #(Q4G_QKV | Q4G_GU)    // K = dim
    tst     x9, x16
    b.eq    1f
    tst     x23, x11
    b.ne    Lload_eunsup
1:  tst     x9, #Q4G_O                  // K = q_dim
    b.eq    2f
    tst     x12, x11
    b.ne    Lload_eunsup
2:  tst     x9, #Q4G_DOWN               // K = hidden
    b.eq    3f
    tst     x24, x11
    b.ne    Lload_eunsup
3:  ldr     x9, [x19, #M_Q4E]           // embedding: always Q4_0
    cbz     x9, 4f
    tst     x23, #63
    b.ne    Lload_eunsup
4:
    // ---- range checks: every table read below lies inside the file (x21) ----
.macro INFILE base, len
    adds    x9, \base, \len
    b.cs    Lload_erange
    cmp     x9, x21
    b.hi    Lload_erange
.endm
    ldr     x16, [x22, #H_OFF_TOK]
    mov     x17, #32
    INFILE  x16, x17                    // tokenizer section header
    add     x15, x22, x16
    ldr     x10, [x15]                  // off_b2t
    adds    x10, x10, x16
    b.cs    Lload_erange
    mov     x17, #1024
    INFILE  x10, x17
    ldr     x10, [x15, #8]              // off_offs: u32[vocab+1]
    adds    x10, x10, x16
    b.cs    Lload_erange
    ldr     x17, [x19, #M_VOCAB]
    add     x17, x17, #1
    lsl     x17, x17, #2
    INFILE  x10, x17
    add     x11, x22, x10
    ldr     x17, [x19, #M_VOCAB]
    ldr     w17, [x11, x17, lsl #2]     // total token bytes
    ldr     x10, [x15, #16]             // off_bytes
    adds    x10, x10, x16
    b.cs    Lload_erange
    INFILE  x10, x17
    ldr     x10, [x15, #24]             // off_ht: 2^19 slots x 16 B
    adds    x10, x10, x16
    b.cs    Lload_erange
    mov     x17, #(1 << 23)
    INFILE  x10, x17

    // ---- pointers ----
    ldr     x9, [x22, #H_OFF_TOK]
    add     x9, x22, x9
    str     x9, [x19, #M_TOK]
    ldp     x10, x11, [x9]              // off_b2t, off_offs
    add     x10, x9, x10
    add     x11, x9, x11
    str     x10, [x19, #M_B2T]
    str     x11, [x19, #M_TOFFS]
    ldp     x10, x11, [x9, #16]         // off_bytes, off_ht
    add     x10, x9, x10
    add     x11, x9, x11
    str     x10, [x19, #M_TBYTES]
    str     x11, [x19, #M_HT]
    ldr     x9, [x22, #H_OFF_EMBED]
    add     x9, x22, x9
    str     x9, [x19, #M_EMB]
    ldr     x9, [x22, #H_OFF_LAYERS]
    add     x9, x22, x9
    str     x9, [x19, #M_LAYERS]
    ldr     x9, [x22, #H_LSTRIDE]
    str     x9, [x19, #M_LSTRIDE]
    ldr     x9, [x22, #H_OFF_FNORM]
    add     x9, x22, x9
    str     x9, [x19, #M_FNORM]

    // ---- per-layer tensor offsets (same order as scripts/verify_ref.py) ----
    // row strides: Q8_0 K + K/16 (v1: K + K/8); Q4_0 / Q4_K K/2 + K/16
    ldr     x26, [x19, #M_FP16]
    str     x27, [sp, #-16]!            // x27 = requested ctx; reused for the mask
    ldr     x27, [x19, #M_Q4G]
    RSTRIDE x14, x23, x26               // rs(dim), Q8
    lsr     x9, x23, #1
    add     x9, x9, x23, lsr #4         // rs(dim), Q4
    ldr     x10, [x19, #M_Q4E]
    cmp     x10, #0
    csel    x10, x9, x14, ne
    str     x10, [x19, #M_EMB_RS]       // embedding / tied head
    tst     x27, #Q4G_QKV
    csel    x16, x9, x14, ne            // rs for q, k, v
    tst     x27, #Q4G_GU
    csel    x17, x9, x14, ne            // rs for gate, up
    stp     x16, x17, [sp, #-16]!
    RSTRIDE x15, x12, x26               // rs(qdim)
    lsr     x9, x12, #1
    add     x9, x9, x12, lsr #4
    tst     x27, #Q4G_O
    csel    x15, x9, x15, ne
    RSTRIDE x20, x24, x26               // rs(hidden)
    lsr     x9, x24, #1
    add     x9, x9, x24, lsr #4
    tst     x27, #Q4G_DOWN
    csel    x20, x9, x20, ne
    ldp     x16, x17, [sp], #16
    ldr     x27, [sp], #16
    lsl     x9, x23, #2                 // q_norm = dim*4
    str     x9, [x19, #M_L_QN]
    add     x9, x9, x25, lsl #2
    str     x9, [x19, #M_L_KN]
    add     x9, x9, x25, lsl #2
    str     x9, [x19, #M_L_PN]
    add     x9, x9, x23, lsl #2         // end of norms
.macro NEXTMAT field, rows, rs
    add     x9, x9, #63
    and     x9, x9, #~63
    str     x9, [x19, #\field]
    madd    x9, \rows, \rs, x9
.endm
    NEXTMAT M_L_Q, x12, x16
    NEXTMAT M_L_K, x13, x16
    NEXTMAT M_L_V, x13, x16
    NEXTMAT M_L_O, x23, x15
    NEXTMAT M_L_G, x24, x17
    NEXTMAT M_L_U, x24, x17
    NEXTMAT M_L_D, x23, x20
    ldr     x10, [x19, #M_LSTRIDE]
    cmp     x9, x10
    b.hi    Lload_edim                  // layer tensors exceed layer_stride
    // embedding, layers, final norm inside the file
    ldr     x10, [x22, #H_OFF_EMBED]
    ldr     x11, [x19, #M_VOCAB]
    ldr     x16, [x19, #M_EMB_RS]
    umulh   x12, x11, x16
    cbnz    x12, Lload_erange
    mul     x12, x11, x16
    INFILE  x10, x12
    ldr     x10, [x22, #H_OFF_LAYERS]
    ldr     x11, [x19, #M_NL]
    ldr     x12, [x19, #M_LSTRIDE]
    umulh   x13, x11, x12
    cbnz    x13, Lload_erange
    mul     x12, x11, x12
    INFILE  x10, x12
    ldr     x10, [x22, #H_OFF_FNORM]
    lsl     x12, x23, #2
    INFILE  x10, x12
    // LM head: tied -> the embedding; untied -> Q8_0 [vocab, dim] at H_OFF_LMHEAD
    ldr     x9, [x19, #M_EMB]
    ldr     x10, [x22, #H_OFF_LMHEAD]
    cbz     x10, 1f
    ldr     x11, [x19, #M_VOCAB]
    mul     x12, x11, x14               // vocab * rs(dim): no overflow, checked above
    INFILE  x10, x12
    add     x9, x22, x10
1:  str     x9, [x19, #M_HEAD]

    // ---- context length ----
    ldr     x9, [x19, #M_MAXSEQ]
    cmp     x27, #0
    csel    x27, x9, x27, eq
    cmp     x27, x9
    csel    x27, x9, x27, hi
    str     x27, [x19, #M_CTX]

    // ---- buffers ----
    lsl     x20, x23, #2                // dim*4
    ALLOC   M_X, x20
    ALLOC   M_XB, x20
    ldr     x9, [x19, #M_QDIM]
    cmp     x9, x23
    csel    x9, x9, x23, hi
    lsl     x9, x9, #2
    ALLOC   M_XB2, x9
    ldr     x20, [x19, #M_QDIM]
    lsl     x20, x20, #2
    ALLOC   M_Q, x20
    ALLOC   M_ATT, x20
    ldr     x20, [x19, #M_KVDIM]
    lsl     x20, x20, #2
    ALLOC   M_K, x20
    ALLOC   M_V, x20
    lsl     x20, x24, #2
    ALLOC   M_HB, x20
    ALLOC   M_HB2, x20
    ldr     x20, [x19, #M_VOCAB]
    lsl     x20, x20, #2
    ALLOC   M_LOGITS, x20
    ldr     x9, [x19, #M_NH]
    mul     x20, x9, x27
    lsl     x20, x20, #2
    ALLOC   M_SCORES, x20
    lsl     x20, x25, #2                // (hd/2)*8
    ALLOC   M_INVF, x20
    lsl     x20, x25, #1                // (hd/2)*4
    ALLOC   M_COS, x20
    ALLOC   M_SIN, x20
    // KV: [layer][kv_head][ctx][hd] f32
    mul     x9, x27, x25
    lsl     x9, x9, #2
    str     x9, [x19, #M_KV_HBYTES]
    ldr     x10, [x19, #M_NKV]
    mul     x9, x9, x10
    str     x9, [x19, #M_KV_LBYTES]
    ldr     x10, [x19, #M_NL]
    mul     x20, x9, x10
    ALLOC   M_KC, x20
    ALLOC   M_VC, x20
    // --gpu: attention partials [GPU_BMAX][n_heads][GPU_NP][head_dim + 2] f32
    ADDR    x9, _g_use_gpu
    ldr     x9, [x9]
    cbz     x9, 1f
    lsl     x9, x25, #1
    add     x9, x9, #2                  // head_dim + 2
    ldr     x10, [x19, #M_NH]
    mul     x20, x9, x10
    mov     x10, #(GPU_BMAX * GPU_NP * 4)
    mul     x20, x20, x10
    ALLOC   M_APART, x20
1:  // batched prefill rows (GPU_BMAX tokens; the CPU batch uses the first CPU_PB)
    mov     x9, #(GPU_BMAX * 4)
    mul     x20, x23, x9
    ALLOC   M_BX, x20
    ALLOC   M_BXB, x20
    ldr     x10, [x19, #M_QDIM]
    cmp     x10, x23
    csel    x10, x10, x23, hi
    mov     x9, #(GPU_BMAX * 4)
    mul     x20, x10, x9
    ALLOC   M_BXB2, x20
    ldr     x10, [x19, #M_QDIM]
    mov     x9, #(GPU_BMAX * 4)
    mul     x20, x10, x9
    ALLOC   M_BQ, x20
    ALLOC   M_BATT, x20
    ldr     x10, [x19, #M_KVDIM]
    mov     x9, #(GPU_BMAX * 4)
    mul     x20, x10, x9
    ALLOC   M_BK, x20
    ALLOC   M_BV, x20
    mov     x9, #(GPU_BMAX * 4)
    mul     x20, x24, x9
    ALLOC   M_BHB, x20
    ALLOC   M_BHB2, x20
    mov     x9, #(GPU_BMAX * 4)
    mul     x20, x25, x9
    ALLOC   M_BCOS, x20
    ALLOC   M_BSIN, x20
    mov     x20, #(GPU_BMAX * 4)
    ALLOC   M_BIDS, x20
    mov     x20, #16
    ALLOC   M_TOKS, x20

    // ---- constants ----
    ucvtf   s0, x25
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    str     s0, [x19, #M_SCALE]
    ldr     x0, [x19, #M_INVF]
    mov     x1, x25
    ldr     s0, [x19, #M_THETA]
    bl      _init_rope_freqs
    ldr     x0, [x19, #M_FP16]
    bl      _matmul_set_fp16
    mov     x0, #0
    bl      _matmul_set_wq4
    mov     x0, #0
    b       Lload_ret

// _model_qwen3_ids(g_m x0): Qwen3 special ids, sampling over the whole vocab
// (M_NPICK is set from the header), not Qwen3.5.
FUNC(model_qwen3_ids)
.macro SETID field, val
    mov     x9, #((\val) & 0xFFFF)
    movk    x9, #((\val) >> 16), lsl #16
    str     x9, [x0, #\field]
.endm
    SETID   M_T_EOT, TOK_ENDOFTEXT
    SETID   M_T_IMS, TOK_IM_START
    SETID   M_T_IME, TOK_IM_END
    SETID   M_T_USER, TOK_USER
    SETID   M_T_ASST, TOK_ASSISTANT
    SETID   M_T_NL, TOK_NL
    SETID   M_T_NLNL, TOK_NLNL
    SETID   M_T_THINK, TOK_THINK
    SETID   M_T_THINKE, TOK_THINK_END
    SETID   M_SPEC_END, (TOK_THINK_END + 1)
    str     xzr, [x0, #M_ARCH35]
    ret

Lload_eopen:
    mov     x0, #-1
    b       Lload_ret
Lload_eshort_fd:
    mov     x0, x20
    bl      _close
Lload_eshort:
    mov     x0, #-2
    b       Lload_ret
Lload_ever:
    mov     x0, #-3
    b       Lload_ret
Lload_edim:
    mov     x0, #-4
    b       Lload_ret
Lload_eunsup:
    mov     x0, #-6
    b       Lload_ret
Lload_erange:
    mov     x0, #-7
    b       Lload_ret
Lload_oom:
    mov     x0, #-5
Lload_ret:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

    .zerofill __DATA,__bss,_g_m,M_SIZEOF,6
    .globl _g_m
