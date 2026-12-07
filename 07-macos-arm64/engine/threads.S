// ============================================================================
// threads.S — pthread worker pool for the forward pass (port of the role of
// shared/threads.asm: clone+futex -> pthread_create + os_sync_wait_on_address).
//
//   _tp_init(u64 n)            n = 0: performance cores (hw.perflevel0.physicalcpu)
//   _par_matmul(W, out, K, rows)   rows split evenly over n threads
//   _par_attn(layer, pos)          query heads split evenly over n threads
//   _par_bmatmul(W, out, K, rows)  batched prefill matmul, rows split evenly
//   _par_dn()                      Qwen3.5 DeltaNet heads (M_LINH) split evenly
//                                  (_dn_heads_range, forward35.S)
//
// Dispatch: the main thread writes the job, bumps tp_gen (store-release) and
// runs share 0 itself; worker i (1..n-1) runs share i and adds 1 to tp_done.
// Workers spin on tp_gen (yield) for SPIN_MAX rounds, then sleep in
// os_sync_wait_on_address(&tp_gen, seen, 4) (macOS 14.4+); the main thread
// wakes them only when tp_sleepers > 0. Per-row matmul results do not depend
// on the split, so output is identical for any thread count.
// ============================================================================

#include "engine.h"

#define MAX_THREADS 16
#define SPIN_MAX    200000
#define JOB_MATMUL  0
#define JOB_ATTN    1
#define JOB_BMM     2   // batched prefill matmul (_matmul_q8_0_batch_range)
#define JOB_DN      3   // DeltaNet heads (_dn_heads_range)

// tp_state fields (separate cache lines for the hot counters)
#define T_N        0
#define T_KIND     8
#define T_W        16
#define T_OUT      24
#define T_K        32
#define T_ROWS     40
#define T_LAYER    48
#define T_POS      56
#define T_GEN      128
#define T_DONE     256
#define T_SLEEPERS 384

    .text

FUNC(tp_init)
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x19, x0
    mov     w0, #0x21                   // QOS_CLASS_USER_INTERACTIVE: prefer P-cores
    mov     w1, #0
    bl      _pthread_set_qos_class_self_np
    cbnz    x19, 1f
    // auto: number of performance cores
    sub     sp, sp, #16
    str     xzr, [sp]                   // value (u32 written)
    mov     x9, #4
    str     x9, [sp, #8]                // len
    ADDR    x0, s_perf0
    mov     x1, sp
    add     x2, sp, #8
    mov     x3, #0
    mov     x4, #0
    bl      _sysctlbyname
    ldr     w19, [sp]
    add     sp, sp, #16
    cmp     w0, #0
    mov     x9, #4
    csel    x19, x19, x9, eq            // fallback 4
    cmp     x19, #1
    csinc   x19, x19, xzr, hs           // at least 1
1:  cmp     x19, #MAX_THREADS
    mov     x9, #MAX_THREADS
    csel    x19, x9, x19, hi
    ADDR    x20, tp_state
    str     x19, [x20, #T_N]
    mov     x21, #1
2:  cmp     x21, x19
    b.hs    3f
    ADDR    x0, tp_tids
    add     x0, x0, x21, lsl #3
    mov     x1, #0
    ADDR    x2, Lworker
    mov     x3, x21
    bl      _pthread_create
    add     x21, x21, #1
    b       2b
3:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

FUNC(tp_threads)
    ADDR    x9, tp_state
    ldr     x0, [x9, #T_N]
    ret

// Lshare(i): run share i of the current job. Callee-saved x19..x22 used.
Lshare:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    ADDR    x19, tp_state
    ldr     x20, [x19, #T_N]
    mov     x21, x0                     // i
    ldr     x9, [x19, #T_KIND]
    cmp     x9, #JOB_ATTN
    b.eq    2f
    cmp     x9, #JOB_DN
    b.eq    4f
    // matmul: rows [rows*i/n, rows*(i+1)/n)
    ldr     x9, [x19, #T_ROWS]
    mul     x4, x9, x21
    udiv    x4, x4, x20
    add     x10, x21, #1
    mul     x5, x9, x10
    udiv    x5, x5, x20
    ldr     x0, [x19, #T_W]
    ldr     x9, [x19, #T_KIND]
    cbz     x9, 3f
    ldr     x1, [x19, #T_OUT]           // JOB_BMM: (W, out, K, r0, r1)
    ldr     x2, [x19, #T_K]
    mov     x3, x4
    mov     x4, x5
    bl      _matmul_q8_0_batch_range
    b       9f
3:  ADDR    x9, _q8_xf
    ldr     x1, [x9]
    ldr     x2, [x19, #T_OUT]
    ldr     x3, [x19, #T_K]
    ADDR    x9, _g_exact
    ldr     w9, [x9]
    cbz     w9, 1f
    bl      _matmul_q8_f32_range
    b       9f
1:  bl      _matmul_q8_0_range
    b       9f
    // attention: heads [nh*i/n, nh*(i+1)/n)
2:  GM      x9
    ldr     x9, [x9, #M_NH]
    mul     x2, x9, x21
    udiv    x2, x2, x20
    add     x10, x21, #1
    mul     x3, x9, x10
    udiv    x3, x3, x20
    ldr     x0, [x19, #T_LAYER]
    ldr     x1, [x19, #T_POS]
    bl      _attn_range
    b       9f
    // DeltaNet: heads [H*i/n, H*(i+1)/n)
4:  GM      x9
    ldr     x9, [x9, #M_LINH]
    mul     x0, x9, x21
    udiv    x0, x0, x20
    add     x10, x21, #1
    mul     x1, x9, x10
    udiv    x1, x1, x20
    bl      _dn_heads_range
9:  ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret

// Lrun: publish the job (fields already written), run share 0, wait for workers
Lrun:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    ADDR    x19, tp_state
    ldr     x20, [x19, #T_N]
    cmp     x20, #1
    b.ls    1f
    str     wzr, [x19, #T_DONE]
    add     x9, x19, #T_GEN
    ldr     w10, [x9]
    add     w10, w10, #1
    stlr    w10, [x9]                   // publish
    dmb     ish
    ldr     w10, [x19, #T_SLEEPERS]
    cbz     w10, 1f
    add     x0, x19, #T_GEN
    mov     x1, #4
    mov     x2, #0
    bl      _os_sync_wake_by_address_all
1:  mov     x0, #0
    bl      Lshare
    cmp     x20, #1
    b.ls    3f
    sub     w20, w20, #1
    add     x9, x19, #T_DONE
2:  ldar    w10, [x9]
    cmp     w10, w20
    b.hs    3f
    yield
    b       2b
3:  ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #32
    ret

// worker thread: x0 = index
Lworker:
    stp     x29, x30, [sp, #-48]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    mov     x21, x0                     // i
    mov     w0, #0x21                   // QOS_CLASS_USER_INTERACTIVE
    mov     w1, #0
    bl      _pthread_set_qos_class_self_np
    ADDR    x19, tp_state
    // seen generation = 0, the value when tp_init created the pool (tp_init runs
    // once, before any dispatch). Reading tp_gen here instead would race with the
    // first job: a worker that starts late would take that job as already seen
    // and the main thread would wait forever for its share.
    mov     w20, #0
1:  mov     x22, #SPIN_MAX & 0xFFFF
    movk    x22, #SPIN_MAX >> 16, lsl #16
2:  add     x9, x19, #T_GEN
    ldar    w10, [x9]
    cmp     w10, w20
    b.ne    4f
    yield
    subs    x22, x22, #1
    b.ne    2b
    // sleep until tp_gen != seen
    add     x9, x19, #T_SLEEPERS
    mov     w10, #1
    ldaddal w10, w11, [x9]
    dmb     ish
    add     x0, x19, #T_GEN
    ldar    w10, [x0]
    cmp     w10, w20
    b.ne    3f
    mov     x1, x20                     // expected value
    mov     x2, #4
    mov     x3, #0
    bl      _os_sync_wait_on_address
3:  add     x9, x19, #T_SLEEPERS
    mov     w10, #-1
    ldaddal w10, w11, [x9]
    b       1b
4:  mov     w20, w10                    // new generation (acquired)
    mov     x0, x21
    bl      Lshare
    add     x9, x19, #T_DONE
    mov     w10, #1
    ldaddal w10, w11, [x9]              // release results
    b       1b

FUNC(par_matmul)
    ADDR    x9, tp_state
    str     xzr, [x9, #T_KIND]
    str     x0, [x9, #T_W]
    str     x1, [x9, #T_OUT]
    str     x2, [x9, #T_K]
    str     x3, [x9, #T_ROWS]
    b       Lrun

FUNC(par_bmatmul)
    ADDR    x9, tp_state
    mov     x10, #JOB_BMM
    str     x10, [x9, #T_KIND]
    str     x0, [x9, #T_W]
    str     x1, [x9, #T_OUT]
    str     x2, [x9, #T_K]
    str     x3, [x9, #T_ROWS]
    b       Lrun

FUNC(par_dn)
    ADDR    x9, tp_state
    mov     x10, #JOB_DN
    str     x10, [x9, #T_KIND]
    b       Lrun

FUNC(par_attn)
    ADDR    x9, tp_state
    mov     x10, #JOB_ATTN
    str     x10, [x9, #T_KIND]
    str     x0, [x9, #T_LAYER]
    str     x1, [x9, #T_POS]
    b       Lrun

    .section __TEXT,__cstring
s_perf0: .asciz "hw.perflevel0.physicalcpu"

    .zerofill __DATA,__bss,tp_state,512,7
    .zerofill __DATA,__bss,tp_tids,(MAX_THREADS*8),3
