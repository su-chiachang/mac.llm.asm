// ============================================================================
// sgemm.S — Generic Thread Pool + High-Throughput NEON/FMA FP32 SGEMM
// AArch64 / Mach-O port of 03-minigpt-train/sgemm.asm (label-by-label; see the
// conventions in train.h).
//
// Exports (x86 register contract kept through the train.h register map):
//   tp_init(x0 = n_threads)                       -> x9 = actual thread count
//   tp_shutdown(void)
//   tp_get_threads(void)                          -> x9
//   tp_run(x0 = fn, x1 = arg)        fn(x0 = tid, x1 = n_threads, x2 = arg)
//   tp_transpose_f32(x0 = src, x1 = dst, x2 = rows, x3 = cols)
//   tp_sgemm(x0 = A, x1 = B, x2 = C, x3 = M, x4 = N, x5 = K, [stack] flags)
//   tp_sgemm_nt(x0 = A, x1 = B, x2 = C, x3 = M, x4 = N, x5 = K,
//               [stack] beta_flag, [stack + 8] scratch_bt)
//   Stack arguments: the caller stores them exactly like the x86 caller
//   (`mov [rsp+0], a` / `mov [rsp+8], b` -> `str a, [sp]` / `str b, [sp, #8]`)
//   and CALLs; since the emulated return address takes a 16-byte slot, x86
//   callee offset [rsp + 8 + n] becomes [sp + 16 + n] here.
//
// Architecture:
//   - Generic parallel dispatch. DEVIATION (OS adaptation, see below): the
//     Linux clone() + futex() workers are replaced by pthreads that sleep in
//     os_sync_wait_on_address() / are woken by os_sync_wake_by_address_all()
//     (macOS 14.4+). The 64-byte cache-line completion slots, the generation
//     counter, the waiter counter and the spin/yield/contention-latch logic
//     are kept unchanged.
//   - Register-blocked 6x16 NEON FMA SGEMM micro-kernel: the 12 YMM
//     accumulators become 24 q registers (ymmN = {vN, v(N+16)}), zero stack
//     traffic in the inner k-loop; NN (A[M,K]@B[K,N]) and TN (A[K,M]^T@B[K,N])
//     plus arbitrary edge dimensions.
//   - Parallelised strictly over disjoint 6x16 output tiles of C, with the
//     same tile decomposition as the x86: every C element is produced by one
//     thread with fused multiply-adds in k order -> bit-for-bit identical
//     results for any thread count.
//
// ---------------------------------------------------------------------------
// Thread-pool protocol and memory ordering (x86 is TSO, AArch64 is not):
//   Publish (tp_run, main thread):
//       plain stores tp_fn, tp_arg            (job fields)
//       LDADDAL tp_gen += 1                   (release: job fields + all the
//                                              caller's input data happen-
//                                              before any acquire of new gen)
//       DMB ISH ; LDR tp_waiters              (store->load fence, see Dekker)
//   Consume (worker):
//       LDAR tp_gen != my_gen  (acquire)  -> then reads tp_stop, tp_fn,
//                                            tp_arg, tp_n_threads, job data
//   Sleep / wake (Dekker pair, x86 `lock` ops are full fences):
//       worker:  LDADDAL tp_waiters += 1 ; DMB ISH ; LDAR tp_gen ; if still
//                my_gen -> os_sync_wait_on_address(&tp_gen, my_gen, 4, 0)
//       main:    LDADDAL tp_gen += 1     ; DMB ISH ; LDR tp_waiters ; if != 0
//                -> os_sync_wake_by_address_all(&tp_gen, 4, 0)
//       With a full barrier between each side's store and load, at least one
//       side sees the other's store: either the worker sees the new gen and
//       does not sleep, or main sees waiters != 0 and wakes. A wake that
//       arrives before the worker is inside the kernel is harmless because
//       os_sync_wait_on_address re-checks *addr == value atomically (FUTEX_WAIT
//       semantics) and returns at once.
//   Completion: worker runs fn, then STLR my_gen -> its 64-byte done slot
//       (release: all of fn's results, and its reads of tp_fn/tp_arg, are
//       ordered before the slot store); main polls each slot with LDAR
//       (acquire) until it equals new_gen, so after tp_run returns every
//       output written by any worker is visible to the caller, and the caller
//       may freely overwrite tp_fn/tp_arg / the job struct for the next run.
//   Shutdown: plain store tp_stop = 1, then LDADDAL tp_gen (release) -> a
//       worker that acquires the new gen also sees tp_stop.
// ============================================================================

#include "train.h"

#define SPIN_LIMIT_FAST     200000
#define SPIN_LIMIT_CONTEND  128
#define WAIT_SPIN_FAST      8000
#define WAIT_SPIN_CONTEND   64
#define WAIT_SPIN_RETRY     32
#define CONTEND_LATCH_YIELDS 8
#define DEFAULT_MAX_THREADS 16

// DEVIATION: worker stacks are allocated by pthread_create (attr stack size)
// instead of mmap(WORKER_STACK_SIZE = 64 KiB): CALL/PUSH use 16-byte slots
// (twice the x86 stack use), so give 2 MiB.
#define TP_PTHREAD_STACK        0x200000
#define TP_PTHREAD_DETACHED     2           // PTHREAD_CREATE_DETACHED (Darwin)
#define TP_PTHREAD_ATTR_SIZE    64          // sizeof(pthread_attr_t) on arm64

// SGEMM job descriptor on stack (72 bytes)
#define SJ_A            0
#define SJ_B            8
#define SJ_C            16
#define SJ_M            24
#define SJ_N            32
#define SJ_K            40
#define SJ_FLAGS        48
#define SJ_M_TILES      56
#define SJ_N_TILES      64

// Acquire load of a 32-bit global (uses x14).
.macro SGEMM_LDARG r, s
    adrp    x14, \s@PAGE
    add     x14, x14, \s@PAGEOFF
    ldar    \r, [x14]
.endm

    .text

    .globl  tp_init
    .globl  tp_shutdown
    .globl  tp_get_threads
    .globl  tp_run
    .globl  tp_transpose_f32
    .globl  tp_sgemm
    .globl  tp_sgemm_nt

// ============================================================================
// GENERIC THREAD POOL (pthread + os_sync address wait + cache-line done slots)
// ============================================================================

// ----------------------------------------------------------------------------
// uint64 tp_init(uint64 n_threads)
// x0 = requested total thread count (0 = auto; clamped to [1, MAX_THREADS])
// Returns actual thread count in x9.
// ----------------------------------------------------------------------------
    .p2align 4
tp_init:
    PUSH    x19
    PUSH    x21
    PUSH    x22

    mov     x21, x0                     // save requested n_threads (0 = auto)
    CALL    sys_detect_cpus
    mov     x22, x9                     // avail_cpus

    cbnz    x21, Ltp_init_chk_min
    // Auto default: min(16, max(1, avail_cpus - 1)) to leave 1 OS headroom core
    mov     x0, x22
    cmp     x0, #1
    b.ls    Ltp_init_auto_one
    sub     x0, x0, #1
    b       Ltp_init_auto_cap
Ltp_init_auto_one:
    mov     x0, #1
Ltp_init_auto_cap:
    cmp     x0, #DEFAULT_MAX_THREADS
    b.le    Ltp_init_chk_max
    mov     x0, #DEFAULT_MAX_THREADS
    b       Ltp_init_chk_max

Ltp_init_chk_min:
    mov     x0, x21
    cmp     x0, #1
    b.ge    Ltp_init_chk_max
    mov     x0, #1
Ltp_init_chk_max:
    cmp     x0, #MAX_THREADS
    b.le    Ltp_init_store_n
    mov     x0, #MAX_THREADS
Ltp_init_store_n:
    STG     x0, tp_n_threads
    STG     wzr, tp_gen
    STG     wzr, tp_stop
    STG     wzr, tp_waiters
    STG     wzr, tp_yields

    ADRG    x9, tp_done_arr
    mov     x3, #0
Ltp_init_clr_lp:
    cmp     x3, #MAX_THREADS
    b.hs    Ltp_init_clr_done
    lsl     x2, x3, #6
    str     wzr, [x9, x2]
    add     x3, x3, #1
    b       Ltp_init_clr_lp
Ltp_init_clr_done:

    cmp     x0, #1
    b.le    Ltp_init_set_spin

    mov     x21, x0
    // DEVIATION: pthread attributes (stack size, detached like a clone()
    // thread that is never joined) instead of the clone flags.
    ADRG    x0, tp_attr
    SYS     pthread_attr_init
    MOVI    w1, TP_PTHREAD_STACK
    SYS     pthread_attr_setstacksize
    mov     x1, #TP_PTHREAD_DETACHED
    SYS     pthread_attr_setdetachstate
    mov     x19, #1
Ltp_init_spawn_lp:
    cmp     x19, x21
    b.hs    Ltp_init_set_spin

    // DEVIATION: pthread_create(&tp_tids[tid], &tp_attr, worker_entry, tid)
    // replaces mmap(stack) + clone(); the tid is passed as the start-routine
    // argument instead of being stored on the child stack.
    ADRG    x0, tp_tids
    add     x0, x0, x19, lsl #3
    ADRG    x1, tp_attr
    adr     x2, Ltp_init_worker_entry
    mov     x3, x19
    SYS     pthread_create
    cbnz    x9, Ltp_init_spawn_fail     // returns 0 or a positive errno

    add     x19, x19, #1
    b       Ltp_init_spawn_lp

Ltp_init_spawn_fail:
    STG     x19, tp_n_threads
Ltp_init_set_spin:
    LDG     x9, tp_n_threads
    cmp     x9, x22
    b.lo    Ltp_init_spin_fast
    mov     w12, #SPIN_LIMIT_CONTEND
    STG     w12, tp_worker_spin
    mov     w12, #WAIT_SPIN_CONTEND
    STG     w12, tp_wait_spin
    b       Ltp_init_done
Ltp_init_spin_fast:
    MOVI    w12, SPIN_LIMIT_FAST
    STG     w12, tp_worker_spin
    mov     w12, #WAIT_SPIN_FAST
    STG     w12, tp_wait_spin
Ltp_init_done:
    LDG     x9, tp_n_threads
    POP     x22
    POP     x21
    POP     x19
    RET

// pthread start routine (AAPCS: x0 = tid, on a fresh 16-byte aligned pthread
// stack). Sets up the x86 worker state (r12 = tid, r13d = my_gen = 0) and
// enters the translated worker loop, which uses the x86-emulation
// conventions (CALLR / RET on this stack). It never returns.
    .p2align 4
Ltp_init_worker_entry:
    mov     x21, x0                     // r12 = worker tid (1 .. n_threads - 1)
    mov     w22, #0                     // my_gen = 0

Ltp_init_worker_wait:
    LDG     w3, tp_worker_spin
    cbz     w3, Ltp_init_enter_futex
Ltp_init_spin_lp:
    SGEMM_LDARG w9, tp_gen              // acquire: job fields visible if new
    cmp     w9, w22
    b.ne    Ltp_init_got_job
    yield                               // pause
    subs    w3, w3, #1
    b.ne    Ltp_init_spin_lp

Ltp_init_enter_futex:
    ADRG    x14, tp_waiters
    mov     w12, #1
    ldaddal w12, w12, [x14]             // lock inc dword [tp_waiters]
    dmb     ish                         // store->load fence (Dekker with tp_run)
    SGEMM_LDARG w9, tp_gen
    cmp     w9, w22
    b.ne    Ltp_init_unwait

    // DEVIATION: os_sync_wait_on_address(&tp_gen, my_gen, 4, NONE) replaces
    // futex(FUTEX_WAIT_PRIVATE); returns immediately if tp_gen != my_gen;
    // any error/spurious return just re-runs the loop as in the x86.
    ADRG    x0, tp_gen
    mov     w1, w22
    mov     x2, #4
    mov     x3, #0
    SYS     os_sync_wait_on_address

Ltp_init_unwait:
    ADRG    x14, tp_waiters
    mov     w12, #-1
    ldaddal w12, w12, [x14]             // lock dec dword [tp_waiters]
    b       Ltp_init_worker_wait

Ltp_init_got_job:
    LDG     w12, tp_stop                // ordered after the acquire of tp_gen
    cbnz    w12, Ltp_init_worker_exit
    mov     w22, w9                     // latch new_gen

    // Call tp_fn(tid = x21, n_threads, tp_arg)
    mov     x0, x21
    LDG     x1, tp_n_threads
    LDG     x2, tp_arg
    LDG     x9, tp_fn
    CALLR   x9

    // Signal completion on worker's private 64B cache line (release: fn's
    // results are visible to the main thread's acquire of this slot)
    ADRG    x9, tp_done_arr
    lsl     x3, x21, #6
    add     x9, x9, x3
    stlr    w22, [x9]
    b       Ltp_init_worker_wait

Ltp_init_worker_exit:
    // DEVIATION: pthread_exit(NULL) instead of SYS_exit (thread exit).
    mov     x0, #0
    bl      _pthread_exit
    brk     #0                          // hlt

// ----------------------------------------------------------------------------
// void tp_shutdown(void)
// ----------------------------------------------------------------------------
    .p2align 4
tp_shutdown:
    LDG     x9, tp_n_threads
    cmp     x9, #1
    b.le    Ltp_shutdown_ret
    mov     w12, #1
    STG     w12, tp_stop
    ADRG    x0, tp_gen
    mov     w12, #1
    ldaddal w12, w12, [x0]              // lock inc (release: orders tp_stop)
    // DEVIATION: os_sync_wake_by_address_all(&tp_gen, 4, NONE) replaces
    // FUTEX_WAKE(ALL); -ENOENT (nobody waiting) is success and ignored.
    mov     x1, #4
    mov     x2, #0
    SYS     os_sync_wake_by_address_all
Ltp_shutdown_ret:
    RET

// ----------------------------------------------------------------------------
// uint64 tp_get_threads(void)
// ----------------------------------------------------------------------------
    .p2align 4
tp_get_threads:
    LDG     x9, tp_n_threads
    cbnz    x9, Ltp_get_threads_ok
    mov     x9, #1
Ltp_get_threads_ok:
    RET

// ----------------------------------------------------------------------------
// void tp_run(void (*fn)(uint64 tid, uint64 n_threads, void *arg), void *arg)
// x0 = fn, x1 = arg
// ----------------------------------------------------------------------------
    .p2align 4
tp_run:
    LDG     x9, tp_n_threads
    cmp     x9, #1
    b.le    Ltp_run_single

    PUSH    x19
    PUSH    x21                         // (x86 `sub rsp, 8` pad not needed)
    mov     x19, x9                     // n_threads

    STG     x0, tp_fn
    STG     x1, tp_arg

    ADRG    x14, tp_gen
    mov     w12, #1
    ldaddal w12, w21, [x14]             // lock xadd (release publishes job)
    add     w21, w21, #1                // w21 = new_gen
    dmb     ish                         // store->load fence (Dekker w/ worker)

    LDG     w12, tp_waiters
    cbz     w12, Ltp_run_run_main
    // DEVIATION: os_sync_wake_by_address_all replaces FUTEX_WAKE(ALL).
    ADRG    x0, tp_gen
    mov     x1, #4
    mov     x2, #0
    SYS     os_sync_wake_by_address_all

Ltp_run_run_main:
    mov     x0, #0                      // tid = 0
    mov     x1, x19                     // n_threads
    LDG     x2, tp_arg
    LDG     x9, tp_fn
    CALLR   x9

    // Wait for workers 1 .. n_threads - 1
    ADRG    x0, tp_done_arr
    mov     x4, #1
    LDG     w5, tp_wait_spin
Ltp_run_wait_tid:
    cmp     x4, x19
    b.hs    Ltp_run_done
    lsl     x2, x4, #6
Ltp_run_spin_tid:
    add     x13, x0, x2
    ldar    w12, [x13]                  // acquire: worker's results visible
    cmp     w12, w21
    b.eq    Ltp_run_next_tid
    cbz     w5, Ltp_run_yield_tid
    yield                               // pause
    sub     w5, w5, #1
    b       Ltp_run_spin_tid
Ltp_run_yield_tid:
    LDG     w12, tp_worker_spin
    cmp     w12, #SPIN_LIMIT_CONTEND
    b.eq    Ltp_run_do_yield
    LDG     w12, tp_yields
    add     w12, w12, #1
    STG     w12, tp_yields
    cmp     w12, #CONTEND_LATCH_YIELDS
    b.lo    Ltp_run_do_yield
    mov     w12, #SPIN_LIMIT_CONTEND
    STG     w12, tp_worker_spin
    mov     w12, #WAIT_SPIN_CONTEND
    STG     w12, tp_wait_spin
Ltp_run_do_yield:
    SYS     sched_yield
    mov     w5, #WAIT_SPIN_RETRY
    b       Ltp_run_spin_tid
Ltp_run_next_tid:
    add     x4, x4, #1
    b       Ltp_run_wait_tid

Ltp_run_done:
    dmb     ishld                       // lfence (slots already read with ldar)
    POP     x21
    POP     x19
    RET

Ltp_run_single:
    mov     x9, x0
    mov     x2, x1                      // arg
    mov     x0, #0                      // tid = 0
    mov     x1, #1                      // n_threads = 1
    br      x9                          // tail jump (return slot stays)

// ============================================================================
// PARALLEL TILED MATRIX TRANSPOSE: dst[cols, rows] = src[rows, cols]^T
// ============================================================================

// void tp_transpose_f32(const float *src, float *dst, uint64 rows, uint64 cols)
// x0 = src, x1 = dst, x2 = rows, x3 = cols
    .p2align 4
tp_transpose_f32:
    sub     sp, sp, #48                 // 32B job struct (+ pad, 16B aligned)
    stp     x0, x1, [sp, #0]            // src, dst
    stp     x2, x3, [sp, #16]           // rows, cols
    ADRG    x0, transpose_worker
    mov     x1, sp
    CALL    tp_run
    add     sp, sp, #48
    RET

// void transpose_worker(uint64 tid, uint64 n_threads, void *arg)
// Partition rows in 8-row blocks across threads; inner 8x8 cache-blocked copy.
    .p2align 4
transpose_worker:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24

    ldr     x4,  [x2, #0]               // src
    ldr     x5,  [x2, #8]               // dst
    ldr     x10, [x2, #16]              // rows
    ldr     x11, [x2, #24]              // cols

    // r0 = (rows * tid) / n_threads; r1 = (rows * (tid + 1)) / n_threads
    mul     x9, x10, x0
    udiv    x9, x9, x1
    mov     x21, x9                     // r = r0

    add     x9, x0, #1
    mul     x9, x9, x10
    udiv    x9, x9, x1
    mov     x22, x9                     // r1

    lsl     x23, x10, #2                // dst_row_bytes = rows * 4
    lsl     x24, x11, #2                // src_row_bytes = cols * 4

    // Fast 8x8 SIMD in-register transpose for full 8-row strips
    and     x0, x11, #-8                // cols_8 = cols & ~7
    add     x1, x24, x24, lsl #1        // 3 * src_row_bytes

    .p2align 4
Ltransposew_r8_lp:
    add     x9, x21, #8
    cmp     x9, x22
    b.hi    Ltransposew_r_lp            // < 8 rows left -> scalar tail

    mul     x9, x21, x24
    add     x19, x4, x9                 // src_p = &src[r, 0]
    add     x20, x5, x21, lsl #2        // dst_p = &dst[0, r]

    mov     x3, #0                      // c = 0
    cbz     x0, Ltransposew_c8_tail

    .p2align 4
Ltransposew_c8_lp:
    // Load 8x8 tile: rows r..r+7, cols c..c+7 (ymmN = {vN, v(N+16)})
    add     x9, x19, x3, lsl #2         // row 0
    ldp     q0, q16, [x9]
    add     x12, x9, x24
    ldp     q1, q17, [x12]
    add     x12, x9, x24, lsl #1
    ldp     q2, q18, [x12]
    add     x12, x9, x1
    ldp     q3, q19, [x12]
    add     x9, x9, x24, lsl #2         // row 4
    ldp     q4, q20, [x9]
    add     x12, x9, x24
    ldp     q5, q21, [x12]
    add     x12, x9, x24, lsl #1
    ldp     q6, q22, [x12]
    add     x12, x9, x1
    ldp     q7, q23, [x12]

    // Stage 1: interleave 32-bit pairs (vunpck[lh]ps, per 128-bit lane)
    zip1    v8.4s,  v0.4s,  v1.4s
    zip1    v24.4s, v16.4s, v17.4s
    zip2    v9.4s,  v0.4s,  v1.4s
    zip2    v25.4s, v16.4s, v17.4s
    zip1    v10.4s, v2.4s,  v3.4s
    zip1    v26.4s, v18.4s, v19.4s
    zip2    v11.4s, v2.4s,  v3.4s
    zip2    v27.4s, v18.4s, v19.4s
    zip1    v12.4s, v4.4s,  v5.4s
    zip1    v28.4s, v20.4s, v21.4s
    zip2    v13.4s, v4.4s,  v5.4s
    zip2    v29.4s, v20.4s, v21.4s
    zip1    v14.4s, v6.4s,  v7.4s
    zip1    v30.4s, v22.4s, v23.4s
    zip2    v15.4s, v6.4s,  v7.4s
    zip2    v31.4s, v22.4s, v23.4s

    // Stage 2: combine 64-bit halves within 128-bit lanes
    // (vshufps 0x44 = zip1 .2d, vshufps 0xEE = zip2 .2d, per 128-bit lane)
    zip1    v0.2d,  v8.2d,  v10.2d
    zip1    v16.2d, v24.2d, v26.2d
    zip2    v1.2d,  v8.2d,  v10.2d
    zip2    v17.2d, v24.2d, v26.2d
    zip1    v2.2d,  v9.2d,  v11.2d
    zip1    v18.2d, v25.2d, v27.2d
    zip2    v3.2d,  v9.2d,  v11.2d
    zip2    v19.2d, v25.2d, v27.2d
    zip1    v4.2d,  v12.2d, v14.2d
    zip1    v20.2d, v28.2d, v30.2d
    zip2    v5.2d,  v12.2d, v14.2d
    zip2    v21.2d, v28.2d, v30.2d
    zip1    v6.2d,  v13.2d, v15.2d
    zip1    v22.2d, v29.2d, v31.2d
    zip2    v7.2d,  v13.2d, v15.2d
    zip2    v23.2d, v29.2d, v31.2d

    // Stage 3: vperm2f128 0x20 / 0x31 only selects 128-bit halves:
    //   ymm8  = {lo ymm0, lo ymm4} = {v0, v4}    ymm12 = {hi ymm0, hi ymm4} = {v16, v20}
    //   ymm9  = {v1, v5}  ymm10 = {v2, v6}  ymm11 = {v3, v7}
    //   ymm13 = {v17, v21} ymm14 = {v18, v22} ymm15 = {v19, v23}
    // so it is folded into the store operand selection below (same bytes
    // stored; ymm8..15 are dead afterwards).
    // Store 8 contiguous 32B rows to dst[c..c+7, r..r+7]
    add     x2, x23, x23, lsl #1        // 3 * dst_row_bytes
    stp     q0, q4, [x20]               // ymm8
    add     x12, x20, x23
    stp     q1, q5, [x12]               // ymm9
    add     x12, x20, x23, lsl #1
    stp     q2, q6, [x12]               // ymm10
    add     x12, x20, x2
    stp     q3, q7, [x12]               // ymm11
    add     x20, x20, x23, lsl #2
    stp     q16, q20, [x20]             // ymm12
    add     x12, x20, x23
    stp     q17, q21, [x12]             // ymm13
    add     x12, x20, x23, lsl #1
    stp     q18, q22, [x12]             // ymm14
    add     x12, x20, x2
    stp     q19, q23, [x12]             // ymm15
    add     x20, x20, x23, lsl #2

    add     x3, x3, #8
    cmp     x3, x0
    b.lo    Ltransposew_c8_lp

Ltransposew_c8_tail:
    // Scalar tail for remaining cols [cols_8 .. cols) across rows r..r+7
    cmp     x3, x11
    b.hs    Ltransposew_r8_next
    add     x9, x19, x3, lsl #2
    ldr     w2, [x9]
    str     w2, [x20, #0]
    ldr     w2, [x9, x24]
    str     w2, [x20, #4]
    add     x12, x9, x24, lsl #1
    ldr     w2, [x12]
    str     w2, [x20, #8]
    ldr     w2, [x9, x1]
    str     w2, [x20, #12]
    add     x9, x9, x24, lsl #2
    ldr     w2, [x9]
    str     w2, [x20, #16]
    ldr     w2, [x9, x24]
    str     w2, [x20, #20]
    add     x12, x9, x24, lsl #1
    ldr     w2, [x12]
    str     w2, [x20, #24]
    ldr     w2, [x9, x1]
    str     w2, [x20, #28]
    add     x20, x20, x23
    add     x3, x3, #1
    b       Ltransposew_c8_tail

Ltransposew_r8_next:
    add     x21, x21, #8
    b       Ltransposew_r8_lp

Ltransposew_r_lp:
    cmp     x21, x22
    b.hs    Ltransposew_done
    // src_row = src + r * cols * 4
    mul     x9, x21, x24
    add     x19, x4, x9                 // &src[r, 0]
    // dst_col = dst + r * 4 (steps by rows * 4 per c)
    add     x20, x5, x21, lsl #2        // &dst[0, r]

    mov     x3, #0                      // c = 0
Ltransposew_c_lp:
    cmp     x3, x11
    b.hs    Ltransposew_r_next
    ldr     w9, [x19, x3, lsl #2]
    str     w9, [x20]
    add     x20, x20, x23
    add     x3, x3, #1
    b       Ltransposew_c_lp
Ltransposew_r_next:
    add     x21, x21, #1
    b       Ltransposew_r_lp
Ltransposew_done:
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// PARALLEL FP32 NEON FMA SGEMM (6x16 Register-Blocked Micro-Kernel)
// ============================================================================

// ----------------------------------------------------------------------------
// void tp_sgemm(const float *A, const float *B, float *C,
//               uint64 M, uint64 N, uint64 K, uint64 flags)
// x0=A, x1=B, x2=C, x3=M, x4=N, x5=K, [sp+16]=flags (x86 [rsp+8])
// ----------------------------------------------------------------------------
    .p2align 4
tp_sgemm:
    ldr     x10, [sp, #16]              // 7th arg: flags (before sub sp!)
    sub     sp, sp, #80                 // 72B struct + pad (16B aligned)
    str     x0, [sp, #SJ_A]
    str     x1, [sp, #SJ_B]
    str     x2, [sp, #SJ_C]
    str     x3, [sp, #SJ_M]
    str     x4, [sp, #SJ_N]
    str     x5, [sp, #SJ_K]
    str     x10, [sp, #SJ_FLAGS]

    // m_tiles = (M + 5) / 6
    add     x9, x3, #5
    mov     x11, #6
    udiv    x9, x9, x11
    str     x9, [sp, #SJ_M_TILES]

    // n_tiles = (N + 15) >> 4
    add     x9, x4, #15
    lsr     x9, x9, #4
    str     x9, [sp, #SJ_N_TILES]

    ADRG    x0, sgemm_worker
    mov     x1, sp
    CALL    tp_run

    add     sp, sp, #80
    RET

// ----------------------------------------------------------------------------
// void tp_sgemm_nt(const float *A, const float *B, float *C,
//                  uint64 M, uint64 N, uint64 K, uint64 beta_flag, float *scratch_bt)
// C[M, N] = beta*C + A[M, K] @ B[N, K]^T
// x0=A, x1=B, x2=C, x3=M, x4=N, x5=K, [sp+16]=beta_flag, [sp+24]=scratch_bt
// ----------------------------------------------------------------------------
    .p2align 4
tp_sgemm_nt:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    // 6 pushes = 96B; original [sp+16] is now at [sp+112], [sp+24] at [sp+120]
    mov     x21, x0                     // A
    mov     x22, x2                     // C
    mov     x23, x3                     // M
    mov     x24, x4                     // N
    mov     x19, x5                     // K
    ldr     x20, [sp, #120]             // scratch_bt
    ldr     x10, [sp, #112]             // beta_flag

    sub     sp, sp, #16                 // [sp+0] = 7th arg slot, [sp+8] = beta
    str     x10, [sp, #8]

    // Transpose B[N, K] -> scratch_bt[K, N]
    mov     x0, x1                      // src = B
    mov     x1, x20                     // dst = scratch_bt
    mov     x2, x24                     // rows = N
    mov     x3, x19                     // cols = K
    CALL    tp_transpose_f32

    // Call tp_sgemm(A, scratch_bt, C, M, N, K, beta_flag)
    mov     x0, x21
    mov     x1, x20
    mov     x2, x22
    mov     x3, x23
    mov     x4, x24
    mov     x5, x19
    ldr     x9, [sp, #8]
    str     x9, [sp, #0]                // 7th arg on stack!
    CALL    tp_sgemm

    add     sp, sp, #16
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ----------------------------------------------------------------------------
// void sgemm_worker(uint64 tid, uint64 n_threads, void *arg)
// Executes assigned slice of 6x16 output tiles [t0, t1).
// ----------------------------------------------------------------------------
    .p2align 4
sgemm_worker:
    PUSH    x19
    PUSH    x20
    PUSH    x21
    PUSH    x22
    PUSH    x23
    PUSH    x24
    sub     sp, sp, #112                // 96B of locals (x86 104), 16B aligned

    // Stack locals:
    //   [sp + 0]  = job ptr
    //   [sp + 8]  = a_row_stride (bytes)
    //   [sp + 16] = a_k_stride   (bytes)
    //   [sp + 24] = b_row_stride (= N * 4)
    //   [sp + 32] = n_tiles
    //   [sp + 40] = tiles_left
    //   [sp + 48] = cur_it
    //   [sp + 56] = cur_jt
    //   [sp + 64] = M
    //   [sp + 72] = N
    //   [sp + 80] = K
    //   [sp + 88] = flags
    str     x2, [sp, #0]
    ldr     x4,  [x2, #SJ_M]
    ldr     x5,  [x2, #SJ_N]
    ldr     x10, [x2, #SJ_K]
    ldr     x11, [x2, #SJ_FLAGS]
    str     x4,  [sp, #64]
    str     x5,  [sp, #72]
    str     x10, [sp, #80]
    str     x11, [sp, #88]

    // Strides for A (NN vs TN) and B
    tst     x11, #SGEMM_TRANS_A
    b.ne    Lsgemmw_stride_tn
    // NN: a_row_stride = K * 4, a_k_stride = 4
    lsl     x9, x10, #2
    str     x9, [sp, #8]
    mov     x12, #4
    str     x12, [sp, #16]
    b       Lsgemmw_stride_b
Lsgemmw_stride_tn:
    // TN: a_row_stride = 4, a_k_stride = M * 4
    mov     x12, #4
    str     x12, [sp, #8]
    lsl     x9, x4, #2
    str     x9, [sp, #16]
Lsgemmw_stride_b:
    lsl     x9, x5, #2
    str     x9, [sp, #24]               // b_row_stride = N * 4 = c_row_stride

    // Compute total_tiles = m_tiles * n_tiles
    ldr     x3, [x2, #SJ_N_TILES]
    str     x3, [sp, #32]
    ldr     x9, [x2, #SJ_M_TILES]
    mul     x9, x9, x3                  // total_tiles
    mov     x20, x9

    // t0 = (total_tiles * tid) / n_threads
    mul     x9, x9, x0
    udiv    x9, x9, x1
    mov     x21, x9                     // t0

    // t1 = (total_tiles * (tid + 1)) / n_threads
    add     x9, x0, #1
    mul     x9, x9, x20
    udiv    x9, x9, x1
    subs    x9, x9, x21                 // tiles_left = t1 - t0
    b.le    Lsgemmw_exit
    str     x9, [sp, #40]

    // cur_it = t0 / n_tiles, cur_jt = t0 % n_tiles
    ldr     x12, [sp, #32]
    udiv    x9, x21, x12
    msub    x2, x9, x12, x21
    str     x9, [sp, #48]               // cur_it
    str     x2, [sp, #56]               // cur_jt

Lsgemmw_tile_lp:
    ldr     x9, [sp, #48]               // it
    mov     x12, #6
    mul     x9, x9, x12                 // i = it * 6
    ldr     x19, [sp, #56]              // jt
    lsl     x19, x19, #4                // j = jt * 16

    // Check if full 6x16 tile: (i + 6 <= M) && (j + 16 <= N)
    add     x3, x9, #6
    ldr     x12, [sp, #64]
    cmp     x3, x12
    b.hi    Lsgemmw_edge_tile
    add     x3, x19, #16
    ldr     x12, [sp, #72]
    cmp     x3, x12
    b.hi    Lsgemmw_edge_tile

    // ========================================================================
    // FAST 6x16 NEON FMA MICRO-KERNEL (zero stack accesses inside k-loop!)
    // accumulators ymm0..ymm11 = {v0..v11, v16..v27}
    // ========================================================================
    ldr     x20, [sp, #0]               // job ptr
    // c_ptr = C + (i * N + j) * 4
    ldr     x12, [sp, #72]
    mul     x3, x9, x12
    add     x3, x3, x19
    lsl     x3, x3, #2
    ldr     x12, [x20, #SJ_C]
    add     x3, x3, x12
    mov     x23, x3                     // x23 = c_ptr (preserved across k-loop!)
    ldr     x22, [sp, #24]              // x22 = b_row_stride = c_row_stride = N * 4

    // Initialize ymm0..ymm11 (zero if beta==0, else load C)
    ldr     x12, [sp, #88]
    tst     x12, #SGEMM_BETA_ONE
    b.ne    Lsgemmw_load_c6
    movi    v0.16b,  #0
    movi    v16.16b, #0
    movi    v1.16b,  #0
    movi    v17.16b, #0
    movi    v2.16b,  #0
    movi    v18.16b, #0
    movi    v3.16b,  #0
    movi    v19.16b, #0
    movi    v4.16b,  #0
    movi    v20.16b, #0
    movi    v5.16b,  #0
    movi    v21.16b, #0
    movi    v6.16b,  #0
    movi    v22.16b, #0
    movi    v7.16b,  #0
    movi    v23.16b, #0
    movi    v8.16b,  #0
    movi    v24.16b, #0
    movi    v9.16b,  #0
    movi    v25.16b, #0
    movi    v10.16b, #0
    movi    v26.16b, #0
    movi    v11.16b, #0
    movi    v27.16b, #0
    b       Lsgemmw_prep_k6

Lsgemmw_load_c6:
    mov     x0, x23
    ldp     q0,  q16, [x0]              // ymm0
    ldp     q1,  q17, [x0, #32]         // ymm1
    add     x0, x0, x22
    ldp     q2,  q18, [x0]
    ldp     q3,  q19, [x0, #32]
    add     x0, x0, x22
    ldp     q4,  q20, [x0]
    ldp     q5,  q21, [x0, #32]
    add     x0, x0, x22
    ldp     q6,  q22, [x0]
    ldp     q7,  q23, [x0, #32]
    add     x0, x0, x22
    ldp     q8,  q24, [x0]
    ldp     q9,  q25, [x0, #32]
    add     x0, x0, x22
    ldp     q10, q26, [x0]
    ldp     q11, q27, [x0, #32]

Lsgemmw_prep_k6:
    // x4 = a0 = A + i * a_row_stride
    ldr     x5, [sp, #8]                // a_row_stride
    mul     x4, x9, x5
    ldr     x12, [x20, #SJ_A]
    add     x4, x4, x12                 // a0
    add     x2, x5, x5                  // 2 * a_row_stride
    add     x9, x4, x2
    add     x9, x9, x5                  // x9 = a3 = a0 + 3 * a_row_stride
    ldr     x11, [sp, #16]              // a_k_stride

    // x21 = B + j * 4
    ldr     x21, [x20, #SJ_B]
    add     x21, x21, x19, lsl #2

    ldr     x3, [sp, #80]               // K
    cbz     x3, Lsgemmw_store_c6

    // ymm12 = {v12, v28}, ymm13 = {v13, v29}. The broadcasts ymm14 / ymm15
    // are held in v14 / v15 only (both 128-bit halves of a broadcast are
    // identical, so the upper-half FMAs reuse v14 / v15).
Lsgemmw_k6_lp:
    ldp     q12, q28, [x21]             // B[k, j..j+7]
    ldp     q13, q29, [x21, #32]        // B[k, j+8..j+15]

    ld1r    {v14.4s}, [x4]              // A[i+0, k]
    fmla    v0.4s,  v14.4s, v12.4s
    fmla    v16.4s, v14.4s, v28.4s
    fmla    v1.4s,  v14.4s, v13.4s
    fmla    v17.4s, v14.4s, v29.4s

    add     x12, x4, x5
    ld1r    {v15.4s}, [x12]             // A[i+1, k]
    fmla    v2.4s,  v15.4s, v12.4s
    fmla    v18.4s, v15.4s, v28.4s
    fmla    v3.4s,  v15.4s, v13.4s
    fmla    v19.4s, v15.4s, v29.4s

    add     x12, x4, x2
    ld1r    {v14.4s}, [x12]             // A[i+2, k]
    fmla    v4.4s,  v14.4s, v12.4s
    fmla    v20.4s, v14.4s, v28.4s
    fmla    v5.4s,  v14.4s, v13.4s
    fmla    v21.4s, v14.4s, v29.4s

    ld1r    {v15.4s}, [x9]              // A[i+3, k]
    fmla    v6.4s,  v15.4s, v12.4s
    fmla    v22.4s, v15.4s, v28.4s
    fmla    v7.4s,  v15.4s, v13.4s
    fmla    v23.4s, v15.4s, v29.4s

    add     x12, x9, x5
    ld1r    {v14.4s}, [x12]             // A[i+4, k]
    fmla    v8.4s,  v14.4s, v12.4s
    fmla    v24.4s, v14.4s, v28.4s
    fmla    v9.4s,  v14.4s, v13.4s
    fmla    v25.4s, v14.4s, v29.4s

    add     x12, x9, x2
    ld1r    {v15.4s}, [x12]             // A[i+5, k]
    fmla    v10.4s, v15.4s, v12.4s
    fmla    v26.4s, v15.4s, v28.4s
    fmla    v11.4s, v15.4s, v13.4s
    fmla    v27.4s, v15.4s, v29.4s

    add     x4,  x4,  x11
    add     x9,  x9,  x11
    add     x21, x21, x22
    subs    x3, x3, #1
    b.ne    Lsgemmw_k6_lp

Lsgemmw_store_c6:
    mov     x0, x23
    stp     q0,  q16, [x0]
    stp     q1,  q17, [x0, #32]
    add     x0, x0, x22
    stp     q2,  q18, [x0]
    stp     q3,  q19, [x0, #32]
    add     x0, x0, x22
    stp     q4,  q20, [x0]
    stp     q5,  q21, [x0, #32]
    add     x0, x0, x22
    stp     q6,  q22, [x0]
    stp     q7,  q23, [x0, #32]
    add     x0, x0, x22
    stp     q8,  q24, [x0]
    stp     q9,  q25, [x0, #32]
    add     x0, x0, x22
    stp     q10, q26, [x0]
    stp     q11, q27, [x0, #32]
    b       Lsgemmw_tile_next

    // ========================================================================
    // EDGE TILE MICRO-KERNEL (arbitrary mr in 1..6, nr in 1..16)
    // x9 = i, x19 = j
    // ========================================================================
Lsgemmw_edge_tile:
    ldr     x20, [sp, #0]               // job ptr
    // mr = min(6, M - i) -> x23
    ldr     x23, [sp, #64]
    sub     x23, x23, x9
    cmp     x23, #6
    b.ls    Lsgemmw_mr_ok
    mov     x23, #6
Lsgemmw_mr_ok:
    // nr = min(16, N - j) -> x24
    ldr     x24, [sp, #72]
    sub     x24, x24, x19
    cmp     x24, #16
    b.ls    Lsgemmw_nr_ok
    mov     x24, #16
Lsgemmw_nr_ok:
    // x4 = a_row_base = A + i * a_row_stride
    ldr     x12, [sp, #8]
    mul     x4, x9, x12
    ldr     x12, [x20, #SJ_A]
    add     x4, x4, x12

    // x5 = c_row_base = C + (i * N + j) * 4
    ldr     x12, [sp, #72]
    mul     x5, x9, x12
    add     x5, x5, x19
    lsl     x5, x5, #2
    ldr     x12, [x20, #SJ_C]
    add     x5, x5, x12

    // x10 = b_base = B + j * 4
    ldr     x10, [x20, #SJ_B]
    add     x10, x10, x19, lsl #2

    ldr     x11, [sp, #16]              // a_k_stride
    ldr     x22, [sp, #24]              // b_row_stride = c_row_stride

Lsgemmw_edge_r_lp:
    cbz     x23, Lsgemmw_tile_next

    mov     x21, #0                     // col offset c = 0
Lsgemmw_edge_c8_lp:
    add     x3, x21, #8
    cmp     x3, x24
    b.hi    Lsgemmw_edge_c1_lp

    ldr     x12, [sp, #88]
    tst     x12, #SGEMM_BETA_ONE
    b.ne    Lsgemmw_edge_c8_ld
    movi    v0.16b,  #0
    movi    v16.16b, #0
    b       Lsgemmw_edge_c8_k
Lsgemmw_edge_c8_ld:
    add     x12, x5, x21, lsl #2
    ldp     q0, q16, [x12]              // ymm0
Lsgemmw_edge_c8_k:
    mov     x0, x4                      // a_cur
    add     x1, x10, x21, lsl #2        // b_cur
    ldr     x3, [sp, #80]               // K
    cbz     x3, Lsgemmw_edge_c8_st
    // ymm1 broadcast held in v1; the memory operand [rsi] of vfmadd231ps is
    // loaded into the scratch pair {v2, v18} (ymm2, dead here).
Lsgemmw_edge_c8_klp:
    ld1r    {v1.4s}, [x0]
    ldp     q2, q18, [x1]
    fmla    v0.4s,  v1.4s, v2.4s
    fmla    v16.4s, v1.4s, v18.4s
    add     x0, x0, x11
    add     x1, x1, x22
    subs    x3, x3, #1
    b.ne    Lsgemmw_edge_c8_klp
Lsgemmw_edge_c8_st:
    add     x12, x5, x21, lsl #2
    stp     q0, q16, [x12]
    add     x21, x21, #8
    b       Lsgemmw_edge_c8_lp

Lsgemmw_edge_c1_lp:
    cmp     x21, x24
    b.hs    Lsgemmw_edge_r_next
    ldr     x12, [sp, #88]
    tst     x12, #SGEMM_BETA_ONE
    b.ne    Lsgemmw_edge_c1_ld
    movi    v0.16b, #0
    b       Lsgemmw_edge_c1_k
Lsgemmw_edge_c1_ld:
    ldr     s0, [x5, x21, lsl #2]
Lsgemmw_edge_c1_k:
    mov     x0, x4
    add     x1, x10, x21, lsl #2
    ldr     x3, [sp, #80]
    cbz     x3, Lsgemmw_edge_c1_st
Lsgemmw_edge_c1_klp:
    ldr     s1, [x0]
    ldr     s2, [x1]                    // memory operand of vfmadd231ss
    fmadd   s0, s1, s2, s0              // s0 += s1 * s2 (fused)
    add     x0, x0, x11
    add     x1, x1, x22
    subs    x3, x3, #1
    b.ne    Lsgemmw_edge_c1_klp
Lsgemmw_edge_c1_st:
    str     s0, [x5, x21, lsl #2]
    add     x21, x21, #1
    b       Lsgemmw_edge_c1_lp

Lsgemmw_edge_r_next:
    ldr     x12, [sp, #8]
    add     x4, x4, x12                 // next row of A
    add     x5, x5, x22                 // next row of C
    sub     x23, x23, #1
    b       Lsgemmw_edge_r_lp

Lsgemmw_tile_next:
    ldr     x12, [sp, #40]
    subs    x12, x12, #1
    str     x12, [sp, #40]
    b.eq    Lsgemmw_exit
    ldr     x9, [sp, #56]               // jt
    add     x9, x9, #1
    ldr     x12, [sp, #32]              // n_tiles
    cmp     x9, x12
    b.lo    Lsgemmw_store_jt
    mov     x9, #0
    ldr     x12, [sp, #48]
    add     x12, x12, #1
    str     x12, [sp, #48]              // ++it
Lsgemmw_store_jt:
    str     x9, [sp, #56]
    b       Lsgemmw_tile_lp

Lsgemmw_exit:
    add     sp, sp, #112
    POP     x24
    POP     x23
    POP     x22
    POP     x21
    POP     x20
    POP     x19
    RET

// ============================================================================
// BSS: Thread Pool State
// ============================================================================
    BSS     tp_gen, 4, 6                // own 64-byte line start (as alignb 64)
    BSS     tp_stop, 4, 2
    BSS     tp_worker_spin, 4, 2
    BSS     tp_wait_spin, 4, 2
    BSS     tp_yields, 4, 2
    BSS     tp_n_threads, 8, 3
    BSS     tp_fn, 8, 3
    BSS     tp_arg, 8, 3

    BSS     tp_waiters, 64, 6           // resd 1 + resb 60 on its own line

    BSS     tp_done_arr, (MAX_THREADS * 64), 6

    // DEVIATION: pthread bookkeeping (no x86 counterpart)
    BSS     tp_attr, TP_PTHREAD_ATTR_SIZE, 4
    BSS     tp_tids, (MAX_THREADS * 8), 3
