// ============================================================================
// test_gpu.S — driver for tests/test_gpu.py (Metal kernels vs NEON / NumPy)
//
// stdin : u64 mode, a, b, c
//   mode 0 smoke : a = n, b = base           -> stdout n u32 (tid*3 + base)
//   mode 1 matvec: a = M, b = K; K f32 x; M Q8_0 rows (fp16 scales, K + K/16)
//                  -> stdout M f32 GPU, M f32 CPU (_matmul_q8_f32_range)
//   mode 2 attn  : a = hd, b = nkv, c = group; then u64 ctx, pos0, B, plen, np,
//                  scale (f32 bits), pad, kernel (0 attn_part, 1 attn_prefill), pad; q [B][nkv*group*hd], K, V [nkv][ctx][hd]
//                  -> stdout out [B][nkv*group*hd] (attn_part + attn_merge)
//   mode 3 matmul: a = M, b = K, c = B; B x K f32 x; M Q8_0 rows -> stdout B x M f32
//   mode 4 argmax: a = n; n f32 -> stdout u32 GPU argmax_f32, u32 CPU _argmax_f32
// exit 1 if Metal init / the command buffer fails.
// ============================================================================

#include "../engine/engine.h"
#include "../engine/gpu.h"

    .text

// Lio_all(fd, buf, len, is_write)
Lio_all:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
1:  cbz     x21, 3f
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    cbnz    x22, 2f
    bl      _read
    b       4f
2:  bl      _write
4:  cmp     x0, #0
    b.le    3f
    add     x20, x20, x0
    sub     x21, x21, x0
    b       1b
3:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// Lalloc(len) -> page-aligned anonymous memory, wrapped for the GPU
Lalloc:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    mov     x9, #16383
    add     x19, x0, x9
    and     x19, x19, #~16383
    mov     x0, #0
    mov     x1, x19
    mov     x2, #3
    mov     x3, #0x1002                 // MAP_ANON | MAP_PRIVATE
    mov     x4, #-1
    mov     x5, #0
    bl      _mmap
    mov     x20, x0
    mov     x1, x19
    bl      _gpu_wrap
    mov     x0, x20
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

    .globl _main
    .p2align 2
_main:
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    bl      _gpu_init
    cbnz    x0, Lfail
    mov     x0, #0
    ADDR    x1, hdr
    mov     x2, #32
    mov     x3, #0
    bl      Lio_all
    ADDR    x9, hdr
    ldp     x19, x20, [x9]              // mode, a
    ldp     x21, x22, [x9, #16]         // b, c
    cmp     x19, #2
    b.eq    Lattn
    cmp     x19, #3
    b.eq    Lmatmul
    cmp     x19, #4
    b.eq    Largmax
    cbnz    x19, Lmatvec

    // ---- smoke ----
    lsl     x0, x20, #2
    bl      Lalloc
    mov     x23, x0
    bl      _gpu_begin
    mov     x0, x23
    mov     x1, #0
    bl      _gpu_arg
    mov     x0, x21
    mov     x1, #1
    bl      _gpu_u32
    mov     x0, x20
    mov     x1, #2
    bl      _gpu_u32
    mov     x0, #GP_SMOKE
    mov     x1, x20
    mov     x2, #64
    bl      _gpu_threads
    bl      _gpu_end
    cbnz    x0, Lfail
    mov     x0, #1
    mov     x1, x23
    lsl     x2, x20, #2
    mov     x3, #1
    bl      Lio_all
    b       Lok

Lmatvec:
    // x20 = M, x21 = K; one region: x | W | out_gpu | out_cpu
    add     x24, x21, x21, lsr #4       // row stride
    lsl     x25, x21, #2                // x bytes
    mul     x26, x20, x24               // W bytes
    add     x0, x25, x26
    add     x0, x0, x20, lsl #3
    add     x0, x0, #64
    bl      Lalloc
    mov     x23, x0                     // x
    mov     x0, #0
    mov     x1, x23
    add     x2, x25, x26
    mov     x3, #0
    bl      Lio_all
    add     x25, x23, x25               // W
    add     x26, x25, x26
    add     x26, x26, #63
    and     x26, x26, #~63              // out_gpu; out_cpu = out_gpu + 4M
    bl      _gpu_begin
    mov     x0, x25
    mov     x1, #0
    bl      _gpu_arg
    mov     x0, x23
    mov     x1, #1
    bl      _gpu_arg
    mov     x0, x26
    mov     x1, #2
    bl      _gpu_arg
    mov     x0, x21
    mov     x1, #3
    bl      _gpu_u32
    mov     x0, x20
    mov     x1, #4
    bl      _gpu_u32
    mov     x0, #GP_MATVEC
    add     x1, x20, #(GPU_MV_ROWS - 1)
    lsr     x1, x1, #GPU_MV_SH
    mov     x2, #GPU_MV_TG
    bl      _gpu_groups
    bl      _gpu_end
    cbnz    x0, Lfail
    mov     x0, #1
    bl      _matmul_set_fp16
    mov     x0, x25
    mov     x1, x23
    add     x2, x26, x20, lsl #2
    mov     x3, x21
    mov     x4, #0
    mov     x5, x20
    bl      _matmul_q8_f32_range
    mov     x0, #1
    mov     x1, x26
    lsl     x2, x20, #3
    mov     x3, #1
    bl      Lio_all
    b       Lok
Lattn:
    mov     x0, #0
    ADDR    x1, hdr2
    mov     x2, #64
    mov     x3, #0
    bl      Lio_all
    // x20 hd, x21 nkv, x22 group; x24 = q floats/token, x25 = K floats
    mul     x24, x21, x22
    mul     x24, x24, x20
    ADDR    x9, hdr2
    ldr     x10, [x9]                   // ctx
    mul     x25, x21, x10
    mul     x25, x25, x20
    ldr     x11, [x9, #16]              // B
    ldr     x12, [x9, #32]              // np
    // region: q | K | V | pad (q size) | out | part
    mul     x26, x24, x11               // q floats = out floats
    mov     x0, #12
    mul     x0, x26, x0
    add     x0, x0, x25, lsl #3
    mul     x13, x11, x12
    mul     x13, x13, x21
    mul     x13, x13, x22
    add     x14, x20, #2
    mul     x13, x13, x14
    add     x0, x0, x13, lsl #2
    bl      Lalloc
    mov     x23, x0                     // q
    mov     x0, #0
    mov     x1, x23
    lsl     x2, x26, #2
    add     x2, x2, x25, lsl #3
    mov     x3, #0
    bl      Lio_all
    bl      _gpu_begin
    mov     x0, x23
    mov     x1, #0
    bl      _gpu_arg
    add     x0, x23, x26, lsl #2        // K
    mov     x1, #1
    bl      _gpu_arg
    add     x0, x23, x26, lsl #2
    add     x0, x0, x25, lsl #2         // V
    mov     x1, #2
    bl      _gpu_arg
    add     x0, x23, x26, lsl #3
    add     x0, x0, x25, lsl #3         // out; part follows
    add     x0, x0, x26, lsl #2
    mov     x1, #3
    bl      _gpu_arg
    mov     x0, x20
    mov     x1, #4
    bl      _gpu_u32
    ADDR    x9, hdr2
    ldr     x0, [x9]
    mov     x1, #5
    bl      _gpu_u32
    ADDR    x9, hdr2
    ldr     x0, [x9, #8]
    mov     x1, #6
    bl      _gpu_u32
    mov     x0, x22
    mov     x1, #7
    bl      _gpu_u32
    ADDR    x9, hdr2
    ldr     x0, [x9, #40]
    mov     x1, #8
    bl      _gpu_u32
    ADDR    x9, hdr2
    ldr     x0, [x9, #24]
    mov     x1, #9
    bl      _gpu_u32
    mov     x0, x24
    mov     x1, #10
    bl      _gpu_u32
    ADDR    x9, hdr2
    ldr     x0, [x9, #16]
    mov     x1, #11
    bl      _gpu_u32
    ADDR    x9, hdr2
    ldr     x10, [x9, #48]
    cbz     x10, 1f
    mov     x10, #(8 * GPU_PF_NS)       // attn_prefill: blocks of 8*NS/group tokens
    udiv    x10, x10, x22
    ldr     x3, [x9, #16]
    add     x3, x3, x10
    sub     x3, x3, #1
    udiv    x3, x3, x10
    mov     x0, #GP_ATTNPF
    cmp     x20, #64
    b.ne    3f
    mov     x0, #GP_ATTNPF64
3:  mov     x1, x21
    ldr     x2, [x9, #32]
    mov     x4, #(32 * GPU_PF_NS)
    bl      _gpu_groups3
    b       2f
1:  add     x0, x23, x26, lsl #3
    add     x0, x0, x25, lsl #3         // out
    mov     x1, #11
    bl      _gpu_arg
    ADDR    x9, hdr2
    mov     x0, #GP_ATTN
    mov     x1, x21
    ldr     x2, [x9, #32]
    ldr     x3, [x9, #16]
    mov     x4, #256
    bl      _gpu_groups3
    ADDR    x9, hdr2
    ldr     x10, [x9, #32]
    cmp     x10, #1
    b.eq    5f                          // np == 1: attn_part wrote out
2:
    add     x0, x23, x26, lsl #3
    add     x0, x0, x25, lsl #3
    add     x0, x0, x26, lsl #2         // part
    mov     x1, #0
    bl      _gpu_arg
    add     x0, x23, x26, lsl #3
    add     x0, x0, x25, lsl #3         // out
    mov     x1, #1
    bl      _gpu_arg
    mov     x0, x20
    mov     x1, #2
    bl      _gpu_u32
    ADDR    x9, hdr2
    ldr     x0, [x9, #32]
    mov     x1, #3
    bl      _gpu_u32
    mov     x0, x24
    mov     x1, #4
    bl      _gpu_u32
    ADDR    x9, hdr2
    mov     x0, #GP_AMERGE
    mul     x1, x21, x22
    ldr     x2, [x9, #16]
    mov     x3, #1
    mov     x4, x20
    bl      _gpu_groups3
5:  bl      _gpu_end
    cbnz    x0, Lfail
    mov     x0, #1
    add     x1, x23, x26, lsl #3
    add     x1, x1, x25, lsl #3
    lsl     x2, x26, #2
    mov     x3, #1
    bl      Lio_all
    b       Lok
Lmatmul:
    // x20 = M, x21 = K, x22 = B; region: x | W | out
    add     x24, x21, x21, lsr #4       // row stride
    mul     x25, x21, x22
    lsl     x25, x25, #2                // x bytes
    mul     x26, x20, x24               // W bytes
    add     x0, x25, x26
    mul     x9, x20, x22
    add     x0, x0, x9, lsl #2
    add     x0, x0, #64
    bl      Lalloc
    mov     x23, x0
    mov     x0, #0
    mov     x1, x23
    add     x2, x25, x26
    mov     x3, #0
    bl      Lio_all
    add     x25, x23, x25               // W
    add     x26, x25, x26
    add     x26, x26, #63
    and     x26, x26, #~63              // out
    bl      _gpu_begin
    mov     x0, x25
    mov     x1, #0
    bl      _gpu_arg
    mov     x0, x23
    mov     x1, #1
    bl      _gpu_arg
    mov     x0, x26
    mov     x1, #2
    bl      _gpu_arg
    mov     x0, x21
    mov     x1, #3
    bl      _gpu_u32
    mov     x0, x20
    mov     x1, #4
    bl      _gpu_u32
    mov     x0, x22
    mov     x1, #5
    bl      _gpu_u32
    mov     x0, #GP_MATMUL
    add     x1, x20, #63
    lsr     x1, x1, #6
    add     x2, x22, #31
    lsr     x2, x2, #5
    mov     x3, #1
    mov     x4, #128
    bl      _gpu_groups3
    bl      _gpu_end
    cbnz    x0, Lfail
    mov     x0, #1
    mov     x1, x26
    mul     x2, x20, x22
    lsl     x2, x2, #2
    mov     x3, #1
    bl      Lio_all
    b       Lok

Largmax:
    // x20 = n; one region: x | out (u32 GPU, u32 CPU)
    lsl     x25, x20, #2
    add     x0, x25, #64
    bl      Lalloc
    mov     x23, x0
    mov     x0, #0
    mov     x1, x23
    mov     x2, x25
    mov     x3, #0
    bl      Lio_all
    add     x26, x23, x25
    add     x26, x26, #63
    and     x26, x26, #~63
    bl      _gpu_begin
    mov     x0, x23
    mov     x1, #0
    bl      _gpu_arg
    mov     x0, x20
    mov     x1, #1
    bl      _gpu_u32
    mov     x0, x26
    mov     x1, #2
    bl      _gpu_arg
    mov     x0, #GP_ARGMAX
    mov     x1, #1
    mov     x2, #1024
    bl      _gpu_groups
    bl      _gpu_end
    cbnz    x0, Lfail
    mov     x0, x23
    mov     x1, x20
    bl      _argmax_f32
    str     w0, [x26, #4]
    mov     x0, #1
    mov     x1, x26
    mov     x2, #8
    mov     x3, #1
    bl      Lio_all
    b       Lok
Lok:
    mov     w0, #0
    b       Lret
Lfail:
    mov     w0, #1
Lret:
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

    .zerofill __DATA,__bss,hdr,32,4
    .zerofill __DATA,__bss,hdr2,64,4
