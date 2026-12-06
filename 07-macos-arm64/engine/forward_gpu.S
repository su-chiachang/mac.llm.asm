// ============================================================================
// forward_gpu.S — the Qwen3 decoder forward pass on Metal (--gpu). Same op
// order as engine/forward.S / scripts/verify_ref.py; numerics = CPU --exact
// (Q8_0 weights x FP32 activations). Q4 models (.asmbin v4): each projection
// group, the embedding and the LM head use the matching Q8_0 / Q4_0 / Q4_K
// kernel (GWT / GPIPE), Q4 x FP32 (reference: tests/verify_q4.py --f32-act). All buffers are the CPU ones, wrapped
// with newBufferWithBytesNoCopy at load time (unified memory, no copies).
//
//   _gpu_check() -> 0 | -1     model shapes the Metal kernels support
//   _gpu_forward(tok, pos, want_logits)   one command buffer per token
//   _gpu_forward_async(pos) -> cb   same, token from M_TOKS[pos & 3], argmax of
//       the logits to M_TOKS[(pos + 1) & 3] on the GPU; returns without waiting
//       (splitting it so the GPU starts while the CPU encodes was slower)
//       (--dump-layers: one command buffer per layer, x written after each)
//   _gpu_prefill(ids, n, pos0)   n >= 1 prompt tokens at pos0.., batched in
//       chunks of GPU_BMAX (one command buffer each; weights read once per
//       chunk by matmul_q8). Leaves the last token's final-normed hidden state
//       in M_X and its logits in M_LOGITS, like _gpu_forward(.., 1).
// A failed command buffer is fatal (message already printed, exit 1).
// ============================================================================

#include "engine.h"
#include "gpu.h"

.if GPU_MV_ROWS != (1 << GPU_MV_SH)
    .error "GPU_MV_SH must be log2(GPU_MV_ROWS)"
.endif

    .text

.macro ARGF field, idx
    ldr     x0, [x19, #\field]
    mov     x1, #\idx
    bl      _gpu_arg
.endm
.macro ARGR reg, idx
    mov     x0, \reg
    mov     x1, #\idx
    bl      _gpu_arg
.endm
.macro U32F field, idx                  // 8-byte field, low 32 bits
    ldr     x0, [x19, #\field]
    mov     x1, #\idx
    bl      _gpu_u32
.endm
.macro W32F field, idx                  // 4-byte field (f32 bits)
    ldr     w0, [x19, #\field]
    mov     x1, #\idx
    bl      _gpu_u32
.endm
.macro U32R reg, idx
    mov     x0, \reg
    mov     x1, #\idx
    bl      _gpu_u32
.endm
// x10 = weight type of projection group grp: 0 Q8_0, else M_Q4T (1 Q4_0, 2 Q4_K)
.macro GWT grp
    ldr     x9, [x19, #M_Q4G]
    ldr     x10, [x19, #M_Q4T]
    tst     x9, #\grp
    csel    x10, x10, xzr, ne
.endm
// x0 = pipeline for weight type x10 (clobbers x16)
.macro GPIPE p8, p40, p4k
    mov     x0, #\p8
    cmp     x10, #1
    mov     x16, #\p40
    csel    x0, x16, x0, eq
    cmp     x10, #2
    mov     x16, #\p4k
    csel    x0, x16, x0, eq
.endm
// x26 = layer base + per-layer offset field
.macro LAYW field
    ldr     x9, [x19, #\field]
    add     x26, x23, x9
.endm
// out = W in, W at layer offset field (rows rf, cols kf);
// add=1: out = out + W in (residual add fused, matvec_*_add); grp: Q4 group
.macro GMV wfield, in, out, kf, rf, grp, add=0
    LAYW    \wfield
    ARGR    x26, 0
    ARGF    \in, 1
    ARGF    \out, 2
    U32F    \kf, 3
    U32F    \rf, 4
    ldr     x1, [x19, #\rf]
    add     x1, x1, #(GPU_MV_ROWS - 1)
    lsr     x1, x1, #GPU_MV_SH
    GWT     \grp
.if \add
    GPIPE   GP_MVADD, GP_MVADD_Q40, GP_MVADD_Q4K
.else
    GPIPE   GP_MATVEC, GP_MATVEC_Q40, GP_MATVEC_Q4K
.endif
    mov     x2, #GPU_MV_TG
    bl      _gpu_groups
.endm
// q, k, v = Wq/Wk/Wv xb in one dispatch (matvec_q8_qkv)
.macro GQKV
    LAYW    M_L_Q
    ARGR    x26, 0
    LAYW    M_L_K
    ARGR    x26, 1
    LAYW    M_L_V
    ARGR    x26, 2
    ARGF    M_XB, 3
    ARGF    M_Q, 4
    ARGF    M_K, 5
    ARGF    M_V, 6
    U32F    M_DIM, 7
    U32F    M_QDIM, 8
    U32F    M_KVDIM, 9
    ldr     x1, [x19, #M_QDIM]
    add     x1, x1, #(GPU_MV_ROWS - 1)
    lsr     x1, x1, #GPU_MV_SH
    ldr     x9, [x19, #M_KVDIM]
    add     x9, x9, #(GPU_MV_ROWS - 1)
    lsr     x9, x9, #GPU_MV_SH
    add     x1, x1, x9, lsl #1
    GWT     Q4G_QKV
    GPIPE   GP_MVQKV, GP_MVQKV_Q40, GP_MVQKV_Q4K
    mov     x2, #GPU_MV_TG
    bl      _gpu_groups
.endm
// hb = silu(Wg xb) * (Wu xb) in one dispatch (matvec_q8_glu)
.macro GGLU
    LAYW    M_L_G
    ARGR    x26, 0
    LAYW    M_L_U
    ARGR    x26, 1
    ARGF    M_XB, 2
    ARGF    M_HB, 3
    U32F    M_DIM, 4
    U32F    M_HID, 5
    ldr     x1, [x19, #M_HID]
    add     x1, x1, #(GPU_MV_ROWS - 1)
    lsr     x1, x1, #GPU_MV_SH
    GWT     Q4G_GU
    GPIPE   GP_MVGLU, GP_MVGLU_Q40, GP_MVGLU_Q4K
    mov     x2, #GPU_MV_TG
    bl      _gpu_groups
.endm
// rmsnorm rows: in, out, weight reg, n field, rows reg, threadgroup width
.macro GRMS in, out, wreg, nf, rowsreg, tg
    ARGF    \in, 0
    ARGF    \out, 1
    ARGR    \wreg, 2
    U32F    \nf, 3
    W32F    M_EPS, 4
    mov     x0, #GP_RMSNORM
    mov     x1, \rowsreg
    mov     x2, #\tg
    bl      _gpu_groups
.endm

// batched: out[c][rows] = in[c][K] W^T, c = x21 tokens
.macro GMM wfield, in, out, kf, rf, grp
    LAYW    \wfield
    ARGR    x26, 0
    ARGF    \in, 1
    ARGF    \out, 2
    U32F    \kf, 3
    U32F    \rf, 4
    U32R    x21, 5
    ldr     x1, [x19, #\rf]
    add     x1, x1, #63
    lsr     x1, x1, #6
    add     x2, x21, #31
    lsr     x2, x2, #5
    mov     x3, #1
    mov     x4, #128
    GWT     \grp
    GPIPE   GP_MATMUL, GP_MATMUL_Q40, GP_MATMUL_Q4K
    bl      _gpu_groups3
.endm
// batched x += y over c rows of field nf
.macro GADDB x, y, nf
    ARGF    \x, 0
    ARGF    \y, 1
    ldr     x25, [x19, #\nf]
    mul     x25, x25, x21
    U32R    x25, 2
    mov     x0, #GP_ADD
    mov     x1, x25
    mov     x2, #256
    bl      _gpu_threads
.endm
// batched RoPE on c rows of buf (row stride field strf), heads field headsf
.macro GROPEB buf, headsf, strf
    ARGF    \buf, 0
    ARGF    M_BCOS, 1
    ARGF    M_BSIN, 2
    U32F    M_HD, 3
    ldr     x9, [x19, #\headsf]
    ldr     x10, [x19, #M_HD]
    mul     x25, x9, x10
    lsr     x25, x25, #1
    U32R    x25, 4
    U32F    \strf, 5
    mov     x0, #GP_ROPEB
    add     x1, x25, #63
    lsr     x1, x1, #6
    mov     x2, x21
    mov     x3, #1
    mov     x4, #64
    bl      _gpu_groups3
.endm

FUNC(gpu_check)
    GM      x9
    ldr     x10, [x9, #M_FP16]
    cbz     x10, 1f                     // v1 fp32 scales: not in the Metal kernels
    ldr     x10, [x9, #M_HD]
    cmp     x10, #256
    b.hi    1f
    mov     x11, #256
    udiv    x12, x11, x10
    msub    x12, x12, x10, x11
    cbnz    x12, 1f                     // 256 % hd (rmsnorm / rope groups)
    ldr     x11, [x9, #M_NH]            // attention: group <= 8, group*hd <= 2048
    ldr     x12, [x9, #M_NKV]
    udiv    x13, x11, x12
    msub    x14, x13, x12, x11
    cbnz    x14, 1f
    cmp     x13, #8
    b.hi    1f
    mul     x13, x13, x10
    cmp     x13, #2048
    b.hi    1f
    ldr     x10, [x9, #M_DIM]
    ldr     x11, [x9, #M_HID]
    orr     x10, x10, x11
    ldr     x11, [x9, #M_QDIM]
    orr     x10, x10, x11
    tst     x10, #63                    // 4-byte aligned Q8_0 rows (char4 loads)
    b.ne    1f
    mov     x0, #0
    ret
1:  mov     x0, #-1
    ret

// _gpu_forward_async(pos) -> cb : feed the token in M_TOKS slot pos & 3 at
// pos; the command buffer also computes the logits and their argmax into slot
// (pos + 1) & 3, and is returned committed but not waited for (_gpu_wait).
FUNC(gpu_forward_async)
    mov     x1, x0
    mov     x0, #-1
    mov     x2, #2
FUNC(gpu_forward)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    GM      x19
    mov     x27, x0                     // token (-1: M_TOKS slot pos & 3)
    mov     x20, x1                     // pos
    mov     x21, x2                     // 0 no logits, 1 logits, 2 async + argmax
    // cos/sin for pos (CPU, read by the GPU after commit) in row pos & 1 of
    // M_BCOS / M_BSIN: the previous token's command buffer may still be reading
    // the other row
    and     x9, x20, #1
    ldr     x10, [x19, #M_HD]
    lsl     x10, x10, #1                // (hd/2) * 4 bytes
    mul     x28, x9, x10                // row byte offset, kept for qk_head
    ldr     x0, [x19, #M_BCOS]
    add     x0, x0, x28
    ldr     x1, [x19, #M_BSIN]
    add     x1, x1, x28
    ldr     x2, [x19, #M_INVF]
    ldr     x3, [x19, #M_HD]
    lsr     x3, x3, #1
    mov     x4, x20
    bl      _compute_rope_cs

    bl      _gpu_begin
    cmn     x27, #1
    b.eq    1f
    // x = embed[token]
    ldr     x9, [x19, #M_EMB]
    ldr     x10, [x19, #M_EMB_RS]
    madd    x26, x27, x10, x9
    ARGR    x26, 0
    ARGF    M_X, 1
    U32F    M_DIM, 2
    ldr     x10, [x19, #M_Q4E]
    GPIPE   GP_EMBED, GP_EMBED_Q40, GP_EMBED_Q40
    ldr     x1, [x19, #M_DIM]
    mov     x2, #256
    bl      _gpu_threads
    b       2f
1:  // x = embed[M_TOKS[pos & 3]]  (embed_q8_b, one row)
    ARGF    M_EMB, 0
    ldr     x9, [x19, #M_TOKS]
    and     x10, x20, #3
    add     x0, x9, x10, lsl #2
    mov     x1, #1
    bl      _gpu_arg
    ARGF    M_X, 2
    U32F    M_DIM, 3
    U32F    M_EMB_RS, 4
    ldr     x10, [x19, #M_Q4E]
    GPIPE   GP_EMBEDB, GP_EMBEDB_Q40, GP_EMBEDB_Q40
    ldr     x1, [x19, #M_DIM]
    add     x1, x1, #255
    lsr     x1, x1, #8
    mov     x2, #1
    mov     x3, #1
    mov     x4, #256
    bl      _gpu_groups3
2:
    mov     x22, #0                     // layer
    ldr     x23, [x19, #M_LAYERS]
    mov     x24, #0                     // layer * KV layer bytes
Lg_layer:
    ldr     x9, [x19, #M_NL]
    cmp     x22, x9
    b.hs    Lg_final
    // ---- attention block ----
    mov     x25, #1
    GRMS    M_X, M_XB, x23, M_DIM, x25, 256
    GQKV
    // QK-norm + RoPE on every q / k head, K and V into the cache at pos
    ARGF    M_Q, 0
    ARGF    M_K, 1
    ARGF    M_V, 2
    LAYW    M_L_QN
    ARGR    x26, 3
    LAYW    M_L_KN
    ARGR    x26, 4
    ldr     x9, [x19, #M_BCOS]
    add     x0, x9, x28
    mov     x1, #5
    bl      _gpu_arg
    ldr     x9, [x19, #M_BSIN]
    add     x0, x9, x28
    mov     x1, #6
    bl      _gpu_arg
    ldr     x9, [x19, #M_KC]
    add     x26, x9, x24
    ARGR    x26, 7
    ldr     x9, [x19, #M_VC]
    add     x26, x9, x24
    ARGR    x26, 8
    U32F    M_HD, 9
    U32F    M_CTX, 10
    U32R    x20, 11
    U32F    M_NH, 12
    W32F    M_EPS, 13
    mov     x0, #GP_QKHEAD
    ldr     x1, [x19, #M_NH]
    ldr     x9, [x19, #M_NKV]
    add     x1, x1, x9
    mov     x2, #128
    bl      _gpu_groups
    // attention: n = pos + 1 positions, split in parts (attn_part + attn_merge)
    add     x0, x20, #1
    ldr     x1, [x19, #M_Q]
    ldr     x5, [x19, #M_ATT]
    mov     x2, x20                     // pos0
    mov     x3, #1                      // tokens
    ldr     x4, [x19, #M_QDIM]          // q / out token stride
    bl      Lg_attn
    GMV     M_L_O, M_ATT, M_X, M_QDIM, M_DIM, Q4G_O, 1
    // ---- MLP block ----
    LAYW    M_L_PN
    mov     x25, #1
    GRMS    M_X, M_XB, x26, M_DIM, x25, 256
    GGLU
    GMV     M_L_D, M_HB, M_X, M_HID, M_DIM, Q4G_DOWN, 1

    // debug: x after each layer (--dump-layers) -> flush this command buffer
    ADDR    x9, _g_dump_layers_fd
    ldr     x9, [x9]
    cbz     x9, 1f
    bl      Lg_flush
    ADDR    x9, _g_dump_layers_fd
    ldr     x0, [x9]
    ldr     x1, [x19, #M_X]
    ldr     x2, [x19, #M_DIM]
    lsl     x2, x2, #2
    bl      _write
    bl      _gpu_begin
1:  ldr     x9, [x19, #M_LSTRIDE]
    add     x23, x23, x9
    ldr     x9, [x19, #M_KV_LBYTES]
    add     x24, x24, x9
    add     x22, x22, #1
    b       Lg_layer

Lg_final:
    cbz     x21, 2f
    ldr     x26, [x19, #M_FNORM]
    mov     x25, #1
    GRMS    M_X, M_X, x26, M_DIM, x25, 256
    ldr     x26, [x19, #M_HEAD]         // LM head (tied: = embedding)
    ARGR    x26, 0
    ARGF    M_X, 1
    ARGF    M_LOGITS, 2
    U32F    M_DIM, 3
    U32F    M_VOCAB, 4
    ldr     x1, [x19, #M_VOCAB]
    add     x1, x1, #(GPU_MV_ROWS - 1)
    lsr     x1, x1, #GPU_MV_SH
    ldr     x10, [x19, #M_Q4E]          // LM head: Q4_0 with a Q4_0 (tied) embedding
    GPIPE   GP_MATVEC, GP_MATVEC_Q40, GP_MATVEC_Q4K
    mov     x2, #GPU_MV_TG
    bl      _gpu_groups
    cmp     x21, #2
    b.ne    2f
    // async: next token = argmax(logits) -> M_TOKS slot (pos + 1) & 3
    ARGF    M_LOGITS, 0
    U32F    M_VOCAB, 1
    ldr     x9, [x19, #M_TOKS]
    add     x10, x20, #1
    and     x10, x10, #3
    add     x0, x9, x10, lsl #2
    mov     x1, #2
    bl      _gpu_arg
    mov     x0, #GP_ARGMAX
    mov     x1, #1
    mov     x2, #1024
    bl      _gpu_groups
    bl      _gpu_submit                 // x0 = cb
    b       3f
2:  bl      Lg_flush
3:  ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

FUNC(gpu_prefill)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    GM      x19
    mov     x27, x0                     // ids
    mov     x28, x1                     // tokens left
    mov     x20, x2                     // pos of this chunk's first token
Lp_chunk:
    mov     x21, #GPU_BMAX
    cmp     x28, x21
    csel    x21, x28, x21, lo           // c = min(left, GPU_BMAX)
    // ids -> M_BIDS; cos/sin rows for pos .. pos+c-1 (CPU, same code as decode)
    ldr     x9, [x19, #M_BIDS]
    mov     x10, #0
1:  ldr     w11, [x27, x10, lsl #2]
    str     w11, [x9, x10, lsl #2]
    add     x10, x10, #1
    cmp     x10, x21
    b.lo    1b
    mov     x22, #0
2:  ldr     x9, [x19, #M_HD]
    lsl     x9, x9, #1                  // (hd/2) * 4 bytes per row
    mul     x9, x9, x22
    ldr     x0, [x19, #M_BCOS]
    add     x0, x0, x9
    ldr     x1, [x19, #M_BSIN]
    add     x1, x1, x9
    ldr     x2, [x19, #M_INVF]
    ldr     x3, [x19, #M_HD]
    lsr     x3, x3, #1
    add     x4, x20, x22
    bl      _compute_rope_cs
    add     x22, x22, #1
    cmp     x22, x21
    b.lo    2b

    bl      _gpu_begin
    // x[b] = embed[ids[b]]
    ARGF    M_EMB, 0
    ARGF    M_BIDS, 1
    ARGF    M_BX, 2
    U32F    M_DIM, 3
    U32F    M_EMB_RS, 4
    ldr     x10, [x19, #M_Q4E]
    GPIPE   GP_EMBEDB, GP_EMBEDB_Q40, GP_EMBEDB_Q40
    ldr     x1, [x19, #M_DIM]
    add     x1, x1, #255
    lsr     x1, x1, #8
    mov     x2, x21
    mov     x3, #1
    mov     x4, #256
    bl      _gpu_groups3

    mov     x22, #0                     // layer
    ldr     x23, [x19, #M_LAYERS]
    mov     x24, #0                     // layer * KV layer bytes
Lp_layer:
    ldr     x9, [x19, #M_NL]
    cmp     x22, x9
    b.hs    Lp_final
    // ---- attention block ----
    GRMS    M_BX, M_BXB, x23, M_DIM, x21, 256
    GMM     M_L_Q, M_BXB, M_BQ, M_DIM, M_QDIM, Q4G_QKV
    GMM     M_L_K, M_BXB, M_BK, M_DIM, M_KVDIM, Q4G_QKV
    GMM     M_L_V, M_BXB, M_BV, M_DIM, M_KVDIM, Q4G_QKV
    LAYW    M_L_QN
    ldr     x9, [x19, #M_NH]
    mul     x25, x9, x21
    GRMS    M_BQ, M_BQ, x26, M_HD, x25, 128
    LAYW    M_L_KN
    ldr     x9, [x19, #M_NKV]
    mul     x25, x9, x21
    GRMS    M_BK, M_BK, x26, M_HD, x25, 128
    GROPEB  M_BQ, M_NH, M_QDIM
    GROPEB  M_BK, M_NKV, M_KVDIM
    // KV cache rows pos .. pos+c-1
    ARGF    M_BK, 0
    ARGF    M_BV, 1
    ldr     x9, [x19, #M_KC]
    add     x26, x9, x24
    ARGR    x26, 2
    ldr     x9, [x19, #M_VC]
    add     x26, x9, x24
    ARGR    x26, 3
    U32F    M_HD, 4
    U32F    M_CTX, 5
    U32R    x20, 6
    U32F    M_KVDIM, 7
    mov     x0, #GP_KVSTOREB
    ldr     x1, [x19, #M_KVDIM]
    add     x1, x1, #127
    lsr     x1, x1, #7
    mov     x2, x21
    mov     x3, #1
    mov     x4, #128
    bl      _gpu_groups3
    // causal attention for the c tokens
    add     x0, x20, x21                // n_max
    ldr     x1, [x19, #M_BQ]
    mov     x2, x20
    mov     x3, x21
    ldr     x4, [x19, #M_QDIM]
    ldr     x5, [x19, #M_BATT]
    bl      Lg_attn
    GMM     M_L_O, M_BATT, M_BXB2, M_QDIM, M_DIM, Q4G_O
    GADDB   M_BX, M_BXB2, M_DIM
    // ---- MLP block ----
    LAYW    M_L_PN
    GRMS    M_BX, M_BXB, x26, M_DIM, x21, 256
    GMM     M_L_G, M_BXB, M_BHB, M_DIM, M_HID, Q4G_GU
    GMM     M_L_U, M_BXB, M_BHB2, M_DIM, M_HID, Q4G_GU
    ARGF    M_BHB, 0
    ARGF    M_BHB2, 1
    ldr     x25, [x19, #M_HID]
    mul     x25, x25, x21
    U32R    x25, 2
    mov     x0, #GP_SILU
    mov     x1, x25
    mov     x2, #256
    bl      _gpu_threads
    GMM     M_L_D, M_BHB, M_BXB2, M_HID, M_DIM, Q4G_DOWN
    GADDB   M_BX, M_BXB2, M_DIM
    ldr     x9, [x19, #M_LSTRIDE]
    add     x23, x23, x9
    ldr     x9, [x19, #M_KV_LBYTES]
    add     x24, x24, x9
    add     x22, x22, #1
    b       Lp_layer

Lp_final:
    add     x20, x20, x21
    add     x27, x27, x21, lsl #2
    sub     x28, x28, x21
    cbnz    x28, 3f
    // last chunk: M_X = final_norm(x[c-1]); logits = emb M_X (tied LM head)
    ldr     x9, [x19, #M_DIM]
    sub     x10, x21, #1
    mul     x9, x9, x10
    ldr     x0, [x19, #M_BX]
    add     x0, x0, x9, lsl #2
    mov     x1, #0
    bl      _gpu_arg
    ARGF    M_X, 1
    ARGF    M_FNORM, 2
    U32F    M_DIM, 3
    W32F    M_EPS, 4
    mov     x0, #GP_RMSNORM
    mov     x1, #1
    mov     x2, #256
    bl      _gpu_groups
    ARGF    M_HEAD, 0
    ARGF    M_X, 1
    ARGF    M_LOGITS, 2
    U32F    M_DIM, 3
    U32F    M_VOCAB, 4
    ldr     x1, [x19, #M_VOCAB]
    add     x1, x1, #(GPU_MV_ROWS - 1)
    lsr     x1, x1, #GPU_MV_SH
    ldr     x10, [x19, #M_Q4E]          // LM head: Q4_0 with a Q4_0 (tied) embedding
    GPIPE   GP_MATVEC, GP_MATVEC_Q40, GP_MATVEC_Q4K
    mov     x2, #GPU_MV_TG
    bl      _gpu_groups
3:  bl      Lg_flush
    cbnz    x28, Lp_chunk
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// Lg_attn(x0 = n_max, x1 = q, x2 = pos0, x3 = tokens,
//         x4 = q/out token stride in floats, x5 = out)
// Uses x24 (layer KV offset), x19 (_g_m). Part length plen = A *
// ceil(n_max / (A * NP)), np = ceil(n_max / plen); one token: A = GPU_AT_DEC,
// NP = GPU_NP; a batch: A = GPU_AT, NP = GPU_NP_PF. A pure function of
// (n_max, tokens), so a run is bit-reproducible.
Lg_attn:
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    GM      x19
    mov     x27, x1                     // q
    mov     x28, x5                     // out
    mov     x20, x2                     // pos0
    mov     x21, x3                     // tokens
    mov     x22, x4                     // stride
    mov     x9, #(GPU_AT_DEC * GPU_NP)  // decode: fine parts, short n still spreads out
    mov     x10, #(GPU_AT * GPU_NP_PF)  // prefill: query blocks already give parallelism
    cmp     x21, #1
    csel    x9, x10, x9, hi
    mov     x11, #GPU_AT_DEC
    mov     x12, #GPU_AT
    csel    x11, x12, x11, hi           // part length granularity
    add     x10, x0, x9
    sub     x10, x10, #1
    udiv    x10, x10, x9
    mul     x25, x10, x11               // plen
    add     x10, x0, x25
    sub     x10, x10, #1
    udiv    x26, x10, x25               // np
    // attn_part(q, kc, vc, part, hd, ctx, pos0, group, scale, plen, qstr)
    ARGR    x27, 0
    ldr     x9, [x19, #M_KC]
    add     x0, x9, x24
    mov     x1, #1
    bl      _gpu_arg
    ldr     x9, [x19, #M_VC]
    add     x0, x9, x24
    mov     x1, #2
    bl      _gpu_arg
    ARGF    M_APART, 3
    U32F    M_HD, 4
    U32F    M_CTX, 5
    U32R    x20, 6
    ldr     x9, [x19, #M_NH]
    ldr     x10, [x19, #M_NKV]
    udiv    x0, x9, x10
    mov     x1, #7
    bl      _gpu_u32
    W32F    M_SCALE, 8
    U32R    x25, 9
    U32R    x22, 10
    // tokens > 1, hd 128 or 64, 32 % group == 0: attn_prefill_<hd>
    cmp     x21, #1
    b.ls    1f
    ldr     x9, [x19, #M_HD]
    mov     x13, #GP_ATTNPF
    cmp     x9, #128
    b.eq    3f
    mov     x13, #GP_ATTNPF64
    cmp     x9, #64
    b.ne    1f
3:  str     x13, [sp, #-16]!
    ldr     x9, [x19, #M_NH]
    ldr     x10, [x19, #M_NKV]
    udiv    x9, x9, x10                 // group
    mov     x10, #(8 * GPU_PF_NS)
    udiv    x11, x10, x9
    msub    x12, x11, x9, x10
    cbnz    x12, 4f
    mov     x20, x11                    // QT tokens per block (pos0 no longer needed)
    U32R    x21, 11
    ldr     x0, [sp], #16
    ldr     x1, [x19, #M_NKV]
    mov     x2, x26
    add     x3, x21, x20
    sub     x3, x3, #1
    udiv    x3, x3, x20
    mov     x4, #(32 * GPU_PF_NS)
    bl      _gpu_groups3
    b       2f
4:  add     sp, sp, #16
1:  ARGR    x28, 11                     // out (np == 1: written directly)
    mov     x0, #GP_ATTN
    ldr     x1, [x19, #M_NKV]
    mov     x2, x26
    mov     x3, x21
    mov     x4, #256
    bl      _gpu_groups3
    cmp     x26, #1
    b.eq    5f                          // single part: no merge
2:
    // attn_merge(part, out, hd, np, qstr)
    ARGF    M_APART, 0
    ARGR    x28, 1
    U32F    M_HD, 2
    U32R    x26, 3
    U32R    x22, 4
    mov     x0, #GP_AMERGE
    ldr     x1, [x19, #M_NH]
    mov     x2, x21
    mov     x3, #1
    ldr     x4, [x19, #M_HD]
    bl      _gpu_groups3
5:  ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret

// commit + wait; a GPU error is fatal
Lg_flush:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      _gpu_end
    cbnz    x0, 1f
    ldp     x29, x30, [sp], #16
    ret
1:  mov     w0, #1
    bl      _exit
