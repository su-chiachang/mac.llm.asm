// ============================================================================
// forward35_gpu.S — the Qwen3.5 forward pass (.asmbin v3) on Metal (--gpu,
// M6.2). Same operation order as engine/forward35.S; numerics = CPU --exact
// (Q8_0 weights x FP32 activations), except that softplus, the decay and beta
// are f32 on the GPU (f64 on the CPU). One token per command buffer: the
// DeltaNet layers are recurrent, so the prompt goes through token by token too
// (main.S prefill_ids), and main.S starts no speculative pos + 1 (its state
// update could not be undone if the token at pos turns out to be EOS).
//
//   _gpu_fw35(tok, pos, mode)   from _gpu_forward / _gpu_forward_async (same
//       arguments: tok -1 = M_TOKS slot pos & 3; mode 0 no logits, 1 logits,
//       2 logits + argmax into M_TOKS slot (pos + 1) & 3, returns the command
//       buffer without waiting)
//
// Per layer (descriptor table, model35.S; slots as forward35.S):
//   xb = rmsnorm(x, in_norm)
//   full attention: P = W_proj xb (q | k | v | gate); qk_head_rot (QK-norm,
//     RoPE on rot_dim dims, K/V into the cache of full-attention ordinal);
//     att = attention (_gpu_attn); att *= sigmoid(gate); x += W_out att
//   Gated DeltaNet: P = W_proj xb (qkv | z); deltanet_step (a/b, conv, l2norm,
//     recurrence, gated norm, silu(z) gating) -> att; x += W_out att
//   xb = rmsnorm(x, post_norm); hb = silu(W_gate xb) * W_up xb; x += W_down hb
// The CPU zeroes the DeltaNet state block at pos 0 (no command buffer is in
// flight then) and writes cos/sin for pos into row pos & 1 of M_BCOS / M_BSIN.
// ============================================================================

#include "engine.h"
#include "gpu.h"

#define DESC_BYTES 136

    .text

// x0 = absolute address of descriptor slot i of the layer (x23)
.macro SLOTA i
    ldr     x0, [x23, #(8 + 8 * \i)]
    ldr     x9, [x19, #M_MM]
    add     x0, x0, x9
.endm
.macro ARGS i, idx
    SLOTA   \i
    mov     x1, #\idx
    bl      _gpu_arg
.endm
// out = W(slot) in, rows = x26 (matvec_q8 / matvec_q8_add by pipe)
.macro GMV35 slot, in, out, kf, pipe
    ARGS    \slot, 0
    ARGF    \in, 1
    ARGF    \out, 2
    U32F    \kf, 3
    U32R    x26, 4
    add     x1, x26, #(GPU_MV_ROWS - 1)
    lsr     x1, x1, #GPU_MV_SH
    mov     x0, #\pipe
    mov     x2, #GPU_MV_TG
    bl      _gpu_groups
.endm
// out = rmsnorm(in) * w, one row of dim, w address in x26
.macro RMS35 in, out
    ARGF    \in, 0
    ARGF    \out, 1
    ARGR    x26, 2
    U32F    M_DIM, 3
    W32F    M_EPS, 4
    mov     x0, #GP_RMSNORM
    mov     x1, #1
    mov     x2, #256
    bl      _gpu_groups
.endm

FUNC(gpu_fw35)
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
    mov     x21, x2                     // mode
    cbnz    x20, 1f                     // start of a sequence: zero every DeltaNet
    ldr     x0, [x19, #M_DNS]           // state and conv history
    ldr     x1, [x19, #M_DNZ]
    bl      _bzero
1:  // cos / sin of the rotary part for pos, row pos & 1 (the previous command
    // buffer may still read the other row)
    and     x9, x20, #1
    ldr     x10, [x19, #M_ROT]
    lsl     x10, x10, #1                // (rot/2) * 4 bytes
    mul     x28, x9, x10
    ldr     x0, [x19, #M_BCOS]
    add     x0, x0, x28
    ldr     x1, [x19, #M_BSIN]
    add     x1, x1, x28
    ldr     x2, [x19, #M_INVF]
    ldr     x3, [x19, #M_ROT]
    lsr     x3, x3, #1
    mov     x4, x20
    bl      _compute_rope_cs

    bl      _gpu_begin
    cmn     x27, #1
    b.eq    1f
    ldr     x9, [x19, #M_EMB]           // x = embed[token]
    ldr     x10, [x19, #M_EMB_RS]
    madd    x26, x27, x10, x9
    ARGR    x26, 0
    ARGF    M_X, 1
    U32F    M_DIM, 2
    mov     x0, #GP_EMBED
    ldr     x1, [x19, #M_DIM]
    mov     x2, #256
    bl      _gpu_threads
    b       2f
1:  ARGF    M_EMB, 0                    // x = embed[M_TOKS[pos & 3]]
    ldr     x9, [x19, #M_TOKS]
    and     x10, x20, #3
    add     x0, x9, x10, lsl #2
    mov     x1, #1
    bl      _gpu_arg
    ARGF    M_X, 2
    U32F    M_DIM, 3
    U32F    M_EMB_RS, 4
    mov     x0, #GP_EMBEDB
    ldr     x1, [x19, #M_DIM]
    add     x1, x1, #255
    lsr     x1, x1, #8
    mov     x2, #1
    mov     x3, #1
    mov     x4, #256
    bl      _gpu_groups3
2:
    mov     x22, #0                     // layer
    mov     x24, #0                     // full-attention ordinal * KV layer bytes
    mov     x25, #0                     // DeltaNet ordinal
Lg35_layer:
    ldr     x9, [x19, #M_NL]
    cmp     x22, x9
    b.hs    Lg35_final
    ldr     x23, [x19, #M_LTAB]
    mov     x9, #DESC_BYTES
    madd    x23, x22, x9, x23           // descriptor
    SLOTA   0
    mov     x26, x0
    RMS35   M_X, M_XB
    ldr     w9, [x23]
    cbnz    w9, Lg35_dn

    // ---- full attention (gated) ----
    ldr     x26, [x19, #M_QDIM]
    ldr     x9, [x19, #M_KVDIM]
    add     x26, x26, x9, lsl #1
    ldr     x9, [x19, #M_GATE]
    add     x26, x26, x9                // rows q | k | v | gate
    GMV35   2, M_XB, M_P, M_DIM, GP_MATVEC
    ARGF    M_Q, 0
    ARGF    M_K, 1
    ARGF    M_V, 2
    ARGS    6, 3
    ARGS    7, 4
    ldr     x9, [x19, #M_BCOS]
    add     x0, x9, x28
    mov     x1, #5
    bl      _gpu_arg
    ldr     x9, [x19, #M_BSIN]
    add     x0, x9, x28
    mov     x1, #6
    bl      _gpu_arg
    ldr     x9, [x19, #M_KC]
    add     x0, x9, x24
    mov     x1, #7
    bl      _gpu_arg
    ldr     x9, [x19, #M_VC]
    add     x0, x9, x24
    mov     x1, #8
    bl      _gpu_arg
    U32F    M_HD, 9
    U32F    M_CTX, 10
    U32R    x20, 11
    U32F    M_NH, 12
    W32F    M_EPS, 13
    U32F    M_ROT, 14
    mov     x0, #GP_QKROT
    ldr     x1, [x19, #M_NH]
    ldr     x9, [x19, #M_NKV]
    add     x1, x1, x9
    mov     x2, #128
    bl      _gpu_groups
    add     x0, x20, #1                 // attention over pos + 1 positions (x24)
    ldr     x1, [x19, #M_Q]
    mov     x2, x20
    mov     x3, #1
    ldr     x4, [x19, #M_QDIM]
    ldr     x5, [x19, #M_ATT]
    bl      _gpu_attn
    ldr     x9, [x19, #M_GATE]          // att *= sigmoid(gate)
    cbz     x9, 1f
    ARGF    M_ATT, 0
    ldr     x9, [x19, #M_V]
    ldr     x10, [x19, #M_KVDIM]
    add     x0, x9, x10, lsl #2
    mov     x1, #1
    bl      _gpu_arg
    U32F    M_QDIM, 2
    mov     x0, #GP_SIGMUL
    ldr     x1, [x19, #M_QDIM]
    mov     x2, #256
    bl      _gpu_threads
1:  ldr     x26, [x19, #M_DIM]
    GMV35   3, M_ATT, M_X, M_QDIM, GP_MVADD
    ldr     x9, [x19, #M_KV_LBYTES]
    add     x24, x24, x9
    b       Lg35_mlp

    // ---- Gated DeltaNet ----
Lg35_dn:
    ldr     x26, [x19, #M_CONVD]
    ldr     x9, [x19, #M_VALD]
    add     x26, x26, x9                // rows qkv | z
    GMV35   2, M_XB, M_P, M_DIM, GP_MATVEC
    ARGF    M_P, 0
    ARGF    M_XB, 1
    ARGS    11, 2                       // W_a
    ARGS    10, 3                       // W_b
    ARGS    6, 4                        // conv_w
    ldr     x9, [x19, #M_CONVD]         // conv history of ordinal x25: 3 rows of convd
    mov     x10, #12
    mul     x9, x9, x10
    ldr     x0, [x19, #M_DNC]
    madd    x0, x25, x9, x0
    mov     x1, #5
    bl      _gpu_arg
    ARGS    7, 6                        // negExpA
    ARGS    8, 7                        // dt_bias
    ARGS    9, 8                        // gnorm_w
    ldr     x9, [x19, #M_LINH]          // states of ordinal x25: H x 64 KiB
    mul     x9, x9, x25
    ldr     x0, [x19, #M_DNS]
    add     x0, x0, x9, lsl #16
    mov     x1, #9
    bl      _gpu_arg
    ARGF    M_ATT, 10
    U32F    M_DIM, 11
    U32F    M_CONVD, 12
    W32F    M_DNQS, 13
    W32F    M_EPS, 14
    mov     x0, #GP_DN
    ldr     x1, [x19, #M_LINH]
    mov     x2, #128
    bl      _gpu_groups
    add     x25, x25, #1
    ldr     x26, [x19, #M_DIM]
    GMV35   3, M_ATT, M_X, M_VALD, GP_MVADD

    // ---- MLP ----
Lg35_mlp:
    SLOTA   1
    mov     x26, x0
    RMS35   M_X, M_XB
    ARGS    4, 0                        // gate rows, then up rows
    SLOTA   4
    ldr     x9, [x19, #M_HID]
    ldr     x10, [x19, #M_EMB_RS]       // rs(dim)
    madd    x0, x9, x10, x0
    mov     x1, #1
    bl      _gpu_arg
    ARGF    M_XB, 2
    ARGF    M_HB, 3
    U32F    M_DIM, 4
    U32F    M_HID, 5
    mov     x0, #GP_MVGLU
    ldr     x1, [x19, #M_HID]
    add     x1, x1, #(GPU_MV_ROWS - 1)
    lsr     x1, x1, #GPU_MV_SH
    mov     x2, #GPU_MV_TG
    bl      _gpu_groups
    ldr     x26, [x19, #M_DIM]
    GMV35   5, M_HB, M_X, M_HID, GP_MVADD

    ADDR    x9, _g_dump_layers_fd       // debug: x after each layer (--dump-layers)
    ldr     x9, [x9]
    cbz     x9, 1f
    bl      _gpu_flush
    ADDR    x9, _g_dump_layers_fd
    ldr     x0, [x9]
    ldr     x1, [x19, #M_X]
    ldr     x2, [x19, #M_DIM]
    lsl     x2, x2, #2
    bl      _write
    bl      _gpu_begin
1:  add     x22, x22, #1
    b       Lg35_layer

Lg35_final:
    cbz     x21, 2f
    ldr     x26, [x19, #M_FNORM]
    RMS35   M_X, M_X
    ARGF    M_HEAD, 0                   // tied head
    ARGF    M_X, 1
    ARGF    M_LOGITS, 2
    U32F    M_DIM, 3
    U32F    M_VOCAB, 4
    mov     x0, #GP_MATVEC
    ldr     x1, [x19, #M_VOCAB]
    add     x1, x1, #(GPU_MV_ROWS - 1)
    lsr     x1, x1, #GPU_MV_SH
    mov     x2, #GPU_MV_TG
    bl      _gpu_groups
    cmp     x21, #2
    b.ne    2f
    ARGF    M_LOGITS, 0                 // next token = argmax over the first npick
    U32F    M_NPICK, 1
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
2:  bl      _gpu_flush
3:  ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
