// ============================================================================
// metal.S — Metal compute host in AArch64 assembly (Objective-C runtime calls
// through objc_msgSend; no Objective-C or Swift source). Port of the role of
// the GPU HAL in PORTING_GPU.md: alloc -> MTLBuffer over existing memory
// (unified memory: newBufferWithBytesNoCopy, no copies), submit_compute ->
// command buffer + serial compute encoder, wait -> waitUntilCompleted.
//
//   _gpu_init() -> 0 | -1 no Metal device | -2 MSL compile error | -3 pipeline
//   _gpu_wrap(ptr, len) -> 0 | -1     ptr 16 KiB aligned; len rounded up to 16 KiB
//   _gpu_begin()                      autorelease pool + command buffer + encoder
//   _gpu_arg(ptr, index)              setBuffer: region containing ptr, offset
//   _gpu_bytes(ptr, len, index)       setBytes (small constants, <= 4 KiB)
//   _gpu_u32(value, index)            setBytes of one u32
//   _gpu_groups(pipe, ngroups, tg)    dispatchThreadgroups (1-D)
//   _gpu_threads(pipe, nthreads, tg)  dispatchThreads (1-D, non-uniform tail)
//   _gpu_groups3(pipe, gx, gy, gz, tg) dispatchThreadgroups {gx, gy, gz} x {tg, 1, 1}
//   _gpu_end() -> 0 | -1 command buffer error | -2 pointer outside every region
//                                     (= _gpu_wait(_gpu_submit()))
//   _gpu_submit() -> cb               end encoding, commit, retain the command
//                                     buffer, pop the autorelease pool: the next
//                                     _gpu_begin can encode while it runs
//   _gpu_wait(cb) -> 0 | -1 | -2      wait, check, add its GPU time, release
//   _gpu_busy_ms() -> d0 = GPU execution time (GPUEndTime - GPUStartTime summed
//                    over command buffers) since the last call, in ms; resets it
//
// objc_msgSend takes the method's own signature in registers (x0 self, x1 SEL,
// x2.. args); MTLSize (24 bytes) goes by reference. MSL is embedded from
// kernels/gpu.metal and compiled at init with MTLMathModeSafe.
// ============================================================================

#include "engine.h"
#include "gpu.h"

#define MAX_REGIONS 64
#define PAGE        16384

// selector ids (order = Lsel_names)
#define S_NEWQUEUE    0
#define S_NEWLIB      1
#define S_NEWFN       2
#define S_NEWPSO      3
#define S_NEWBUF      4
#define S_CMDBUF      5
#define S_ENCODER     6
#define S_SETPSO      7
#define S_SETBUF      8
#define S_SETBYTES    9
#define S_DISPGROUPS  10
#define S_DISPTHREADS 11
#define S_ENDENC      12
#define S_COMMIT      13
#define S_WAIT        14
#define S_STATUS      15
#define S_ERROR       16
#define S_DESC        17
#define S_UTF8        18
#define S_STRUTF8     19
#define S_NEW         20
#define S_SETMATH     21
#define S_NAME        22
#define S_GPUSTART    23
#define S_GPUEND      24
#define NSEL          25

// g_gpu fields
#define G_DEV    0
#define G_QUEUE  8
#define G_LIB    16
#define G_CMD    24
#define G_ENC    32
#define G_POOL   40
#define G_NREG   48
#define G_BAD    56
#define G_BUSY   64             // f64: GPU busy seconds since the last _gpu_busy_ms
#define G_PIPES  72             // up to 40 x 8 (GP_COUNT)
#define G_REG    392            // MAX_REGIONS x {base, len, MTLBuffer}
#define G_SIZE   (G_REG + MAX_REGIONS * 24)
.if GP_COUNT > 40
    .error "G_PIPES holds 40 pipelines"
.endif

.macro MSG id
    ADDR    x1, g_sels
    ldr     x1, [x1, #(\id * 8)]
    bl      _objc_msgSend
.endm

.macro ERRSTR sym
    mov     x0, #2
    ADDR    x1, \sym
    bl      _put_str
.endm

    .text

// Lnsstr(cstr) -> NSString (autoreleased)
Lnsstr:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    mov     x19, x0
    ADDR    x0, s_NSString
    bl      _objc_getClass
    mov     x2, x19
    MSG     S_STRUTF8
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// Lprint_nserr(NSError *) : localizedDescription + "\n" on stderr (nil: nothing)
Lprint_nserr:
    cbz     x0, 1f
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    MSG     S_DESC
    MSG     S_UTF8
    mov     x1, x0
    mov     x0, #2
    bl      _put_str
    ERRSTR  s_nl
    ldp     x29, x30, [sp], #16
1:  ret

FUNC(gpu_init)
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     xzr, [sp, #48]              // NSError *err
    bl      _objc_autoreleasePoolPush
    mov     x22, x0
    ADDR    x19, Lsel_names
    ADDR    x20, g_sels
    mov     x21, #0
1:  ldr     x0, [x19, x21, lsl #3]
    bl      _sel_registerName
    str     x0, [x20, x21, lsl #3]
    add     x21, x21, #1
    cmp     x21, #NSEL
    b.lo    1b
    ADDR    x19, g_gpu
    bl      _MTLCreateSystemDefaultDevice
    cbz     x0, Lgi_nodev
    str     x0, [x19, #G_DEV]
    MSG     S_NEWQUEUE
    str     x0, [x19, #G_QUEUE]
    // options: mathMode = Safe (fast math is the default)
    ADDR    x0, s_MTLCompileOptions
    bl      _objc_getClass
    MSG     S_NEW
    mov     x20, x0
    mov     x2, #0                      // MTLMathModeSafe
    MSG     S_SETMATH
    ADDR    x0, Lmsl
    bl      Lnsstr
    mov     x2, x0
    ldr     x0, [x19, #G_DEV]
    mov     x3, x20
    add     x4, sp, #48
    MSG     S_NEWLIB
    cbz     x0, Lgi_compile
    str     x0, [x19, #G_LIB]
    mov     x21, #0
2:  ADDR    x9, Lpipe_names
    ldr     x0, [x9, x21, lsl #3]
    bl      Lnsstr
    mov     x2, x0
    ldr     x0, [x19, #G_LIB]
    MSG     S_NEWFN
    cbz     x0, Lgi_pipe
    mov     x2, x0
    ldr     x0, [x19, #G_DEV]
    add     x3, sp, #48
    MSG     S_NEWPSO
    cbz     x0, Lgi_pipe
    add     x9, x19, #G_PIPES
    str     x0, [x9, x21, lsl #3]
    add     x21, x21, #1
    cmp     x21, #GP_COUNT
    b.lo    2b
    ERRSTR  s_banner
    ldr     x0, [x19, #G_DEV]
    MSG     S_NAME
    MSG     S_UTF8
    mov     x1, x0
    mov     x0, #2
    bl      _put_str
    ERRSTR  s_nl
    mov     x20, #0
    b       Lgi_ret
Lgi_nodev:
    ERRSTR  s_nodev
    mov     x20, #-1
    b       Lgi_ret
Lgi_compile:
    ERRSTR  s_compile
    ldr     x0, [sp, #48]
    bl      Lprint_nserr
    mov     x20, #-2
    b       Lgi_ret
Lgi_pipe:
    ERRSTR  s_pipe
    ADDR    x9, Lpipe_names
    ldr     x1, [x9, x21, lsl #3]
    mov     x0, #2
    bl      _put_str
    ERRSTR  s_nl
    ldr     x0, [sp, #48]
    bl      Lprint_nserr
    mov     x20, #-3
Lgi_ret:
    mov     x0, x22
    bl      _objc_autoreleasePoolPop
    mov     x0, x20
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret

FUNC(gpu_wrap)
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     x9, #(PAGE - 1)
    add     x20, x1, x9
    and     x20, x20, #~(PAGE - 1)
    ADDR    x21, g_gpu
    ldr     x9, [x21, #G_NREG]
    cmp     x9, #MAX_REGIONS
    b.hs    1f
    ldr     x0, [x21, #G_DEV]
    cbz     x0, 1f
    mov     x2, x19
    mov     x3, x20
    mov     x4, #0                      // MTLResourceStorageModeShared
    mov     x5, #0                      // no deallocator: memory owned by the caller
    MSG     S_NEWBUF
    cbz     x0, 1f
    ldr     x9, [x21, #G_NREG]
    mov     x10, #24
    madd    x10, x9, x10, x21
    add     x10, x10, #G_REG
    stp     x19, x20, [x10]
    str     x0, [x10, #16]
    add     x9, x9, #1
    str     x9, [x21, #G_NREG]
    mov     x0, #0
    b       2f
1:  ERRSTR  s_wrapfail
    mov     x0, #-1
2:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

FUNC(gpu_begin)
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x19, [sp, #16]
    ADDR    x19, g_gpu
    bl      _objc_autoreleasePoolPush
    str     x0, [x19, #G_POOL]
    ldr     x0, [x19, #G_QUEUE]
    MSG     S_CMDBUF
    str     x0, [x19, #G_CMD]
    MSG     S_ENCODER
    str     x0, [x19, #G_ENC]
    ldr     x19, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

FUNC(gpu_arg)
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ADDR    x9, g_gpu
    ldr     x10, [x9, #G_NREG]
    add     x11, x9, #G_REG
1:  cbz     x10, 3f
    ldp     x12, x13, [x11]
    subs    x14, x0, x12
    b.lo    2f
    cmp     x14, x13
    b.hs    2f
    mov     x4, x1
    mov     x3, x14
    ldr     x2, [x11, #16]
    ldr     x0, [x9, #G_ENC]
    MSG     S_SETBUF
    b       4f
2:  add     x11, x11, #24
    sub     x10, x10, #1
    b       1b
3:  mov     x10, #1
    str     x10, [x9, #G_BAD]
4:  ldp     x29, x30, [sp], #16
    ret

FUNC(gpu_bytes)
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x4, x2
    mov     x3, x1
    mov     x2, x0
    ADDR    x9, g_gpu
    ldr     x0, [x9, #G_ENC]
    MSG     S_SETBYTES
    ldp     x29, x30, [sp], #16
    ret

FUNC(gpu_u32)
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     w0, [sp, #16]
    add     x2, sp, #16
    mov     x3, #4
    mov     x4, x1
    ADDR    x9, g_gpu
    ldr     x0, [x9, #G_ENC]
    MSG     S_SETBYTES
    ldp     x29, x30, [sp], #32
    ret

FUNC(gpu_groups3)
    mov     x5, x4                      // tg
    mov     x4, #S_DISPGROUPS
    b       Ldispatch3
FUNC(gpu_groups)
    mov     x3, #S_DISPGROUPS
    b       Ldispatch
FUNC(gpu_threads)
    mov     x3, #S_DISPTHREADS
// Ldispatch(pipe, n, tg, sel id) -> Ldispatch3(pipe, n, 1, 1, sel id, tg)
Ldispatch:
    mov     x5, x2
    mov     x4, x3
    mov     x2, #1
    mov     x3, #1
// Ldispatch3(pipe, gx, gy, gz, sel id, tg)
Ldispatch3:
    stp     x29, x30, [sp, #-112]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    str     x23, [sp, #96]
    mov     x19, x1
    mov     x20, x5
    mov     x21, x4
    mov     x22, x2
    mov     x23, x3
    ADDR    x9, g_gpu
    add     x10, x9, #G_PIPES
    ldr     x2, [x10, x0, lsl #3]
    ldr     x0, [x9, #G_ENC]
    MSG     S_SETPSO
    mov     x9, #1
    str     x19, [sp, #48]              // MTLSize grid {gx, gy, gz}
    stp     x22, x23, [sp, #56]
    str     x20, [sp, #72]              // MTLSize group {tg, 1, 1}
    stp     x9, x9, [sp, #80]
    ADDR    x9, g_gpu
    ldr     x0, [x9, #G_ENC]
    add     x2, sp, #48
    add     x3, sp, #72
    ADDR    x1, g_sels
    ldr     x1, [x1, x21, lsl #3]
    bl      _objc_msgSend
    ldr     x23, [sp, #96]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #112
    ret

FUNC(gpu_end)
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      _gpu_submit
    bl      _gpu_wait
    ldp     x29, x30, [sp], #16
    ret

FUNC(gpu_submit)
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    ADDR    x19, g_gpu
    ldr     x0, [x19, #G_ENC]
    MSG     S_ENDENC
    ldr     x0, [x19, #G_CMD]
    MSG     S_COMMIT
    ldr     x0, [x19, #G_CMD]
    bl      _objc_retain
    mov     x20, x0
    ldr     x0, [x19, #G_POOL]
    bl      _objc_autoreleasePoolPop
    mov     x0, x20
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

FUNC(gpu_wait)
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x21, x0                     // cb
    ADDR    x19, g_gpu
    MSG     S_WAIT
    mov     x0, x21
    MSG     S_STATUS
    mov     x20, #0
    cmp     x0, #4                      // MTLCommandBufferStatusCompleted
    b.eq    1f
    ERRSTR  s_cmdfail
    mov     x0, x21
    MSG     S_ERROR
    bl      Lprint_nserr
    mov     x20, #-1
    b       11f
1:  mov     x0, x21                     // busy time of this command buffer
    MSG     S_GPUEND
    fmov    x22, d0
    mov     x0, x21
    MSG     S_GPUSTART
    fmov    d1, x22
    fsub    d1, d1, d0
    ldr     d0, [x19, #G_BUSY]
    fadd    d0, d0, d1
    str     d0, [x19, #G_BUSY]
11: ldr     x9, [x19, #G_BAD]
    cbz     x9, 2f
    ERRSTR  s_badptr
    str     xzr, [x19, #G_BAD]
    mov     x20, #-2
2:  mov     x0, x21
    bl      _objc_release
    mov     x0, x20
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

FUNC(gpu_busy_ms)
    ADDR    x9, g_gpu
    ldr     d0, [x9, #G_BUSY]
    str     xzr, [x9, #G_BUSY]
    mov     x10, #1000
    ucvtf   d1, x10
    fmul    d0, d0, d1
    ret

    .section __TEXT,__cstring
s_NSString:         .asciz "NSString"
s_MTLCompileOptions: .asciz "MTLCompileOptions"
s_nl:               .asciz "\n"
s_banner:           .asciz "[gpu] Metal device: "
s_nodev:            .asciz "error: no Metal device\n"
s_compile:          .asciz "error: Metal shader compile failed:\n"
s_pipe:             .asciz "error: Metal pipeline failed: "
s_wrapfail:         .asciz "error: newBufferWithBytesNoCopy failed (alignment / region table)\n"
s_cmdfail:          .asciz "error: Metal command buffer failed: "
s_badptr:           .asciz "error: GPU argument outside every wrapped buffer\n"
n_0:  .asciz "newCommandQueue"
n_1:  .asciz "newLibraryWithSource:options:error:"
n_2:  .asciz "newFunctionWithName:"
n_3:  .asciz "newComputePipelineStateWithFunction:error:"
n_4:  .asciz "newBufferWithBytesNoCopy:length:options:deallocator:"
n_5:  .asciz "commandBuffer"
n_6:  .asciz "computeCommandEncoder"
n_7:  .asciz "setComputePipelineState:"
n_8:  .asciz "setBuffer:offset:atIndex:"
n_9:  .asciz "setBytes:length:atIndex:"
n_10: .asciz "dispatchThreadgroups:threadsPerThreadgroup:"
n_11: .asciz "dispatchThreads:threadsPerThreadgroup:"
n_12: .asciz "endEncoding"
n_13: .asciz "commit"
n_14: .asciz "waitUntilCompleted"
n_15: .asciz "status"
n_16: .asciz "error"
n_17: .asciz "localizedDescription"
n_18: .asciz "UTF8String"
n_19: .asciz "stringWithUTF8String:"
n_20: .asciz "new"
n_21: .asciz "setMathMode:"
n_22: .asciz "name"
n_23: .asciz "GPUStartTime"
n_24: .asciz "GPUEndTime"
k_smoke:  .asciz "smoke"
k_matvec: .asciz "matvec_q8"
k_embed:  .asciz "embed_q8"
k_rms:    .asciz "rmsnorm"
k_attn:   .asciz "attn_part"
k_add:    .asciz "vec_add"
k_silu:   .asciz "silu_mul"
k_amerge: .asciz "attn_merge"
k_matmul: .asciz "matmul_q8"
k_embedb: .asciz "embed_q8_b"
k_ropeb:  .asciz "rope_b"
k_kvb:    .asciz "kv_store_b"
k_attnpf: .asciz "attn_prefill_128"
k_attnpf64: .asciz "attn_prefill_64"
k_mvadd:  .asciz "matvec_q8_add"
k_mvqkv:  .asciz "matvec_q8_qkv"
k_mvglu:  .asciz "matvec_q8_glu"
k_qkhead: .asciz "qk_head"
k_argmax: .asciz "argmax_f32"
k_mv40:     .asciz "matvec_q4_0"
k_mvadd40:  .asciz "matvec_q4_0_add"
k_mvqkv40:  .asciz "matvec_q4_0_qkv"
k_mvglu40:  .asciz "matvec_q4_0_glu"
k_mm40:     .asciz "matmul_q4_0"
k_mv4k:     .asciz "matvec_q4k"
k_mvadd4k:  .asciz "matvec_q4k_add"
k_mvqkv4k:  .asciz "matvec_q4k_qkv"
k_mvglu4k:  .asciz "matvec_q4k_glu"
k_mm4k:     .asciz "matmul_q4k"
k_embed40:  .asciz "embed_q4_0"
k_embedb40: .asciz "embed_q4_0_b"
k_qkrot:    .asciz "qk_head_rot"
k_sigmul:   .asciz "sigmoid_mul"
k_dn:       .asciz "deltanet_step"

    .section __TEXT,__const
Lmsl:
    .incbin "gpu.metal"
    .byte   0

    .section __DATA,__const
    .p2align 3
Lsel_names:
    .quad n_0, n_1, n_2, n_3, n_4, n_5, n_6, n_7, n_8, n_9, n_10, n_11
    .quad n_12, n_13, n_14, n_15, n_16, n_17, n_18, n_19, n_20, n_21, n_22, n_23, n_24
Lpipe_names:                            // order = GP_* in engine/gpu.h
    .quad k_smoke, k_matvec, k_embed, k_rms, k_attn, k_add, k_silu, k_amerge
    .quad k_matmul, k_embedb, k_ropeb, k_kvb, k_attnpf, k_attnpf64
    .quad k_mvadd, k_mvqkv, k_mvglu, k_qkhead, k_argmax
    .quad   k_mv40, k_mvadd40, k_mvqkv40, k_mvglu40, k_mm40
    .quad   k_mv4k, k_mvadd4k, k_mvqkv4k, k_mvglu4k, k_mm4k
    .quad   k_embed40, k_embedb40
    .quad   k_qkrot, k_sigmul, k_dn

    .zerofill __DATA,__bss,g_sels,(NSEL*8),3
    .zerofill __DATA,__bss,g_gpu,G_SIZE,6
    .zerofill __DATA,__bss,_g_use_gpu,8,3   // 1 = --gpu (set before model_load)
    .globl _g_use_gpu
