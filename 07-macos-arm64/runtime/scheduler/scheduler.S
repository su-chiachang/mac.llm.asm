// ============================================================================
// scheduler.S — AArch64 / Mach-O port of 00-engine/runtime/scheduler
// (scheduler.asm + radix.inc + batch.inc + verify.inc): paged KV cache,
// radix prefix cache, continuous batching and speculative verification.
// Same C ABI as the x86-64 library (sb_* functions, scheduler_abi.h layouts),
// checked by the unchanged 00-engine/runtime/scheduler/test_reference.py.
//
// Mechanical translation: labels and control flow follow the NASM source so a
// failing case can be compared line by line. Register map (x86 -> AArch64):
//   rdi x0  rsi x1  rdx x2  rcx x3  r8 x4  r9 x5  rax x9  r10 x10  r11 x11
//   rbx x19  rbp x20  r12 x21  r13 x22  r14 x23  r15 x24
//   scratch x12-x14 (never live across a call); CF results x15 (0/1).
// Internal bodies (L*) return in x9 like the x86 helpers return in rax, and
// keep the x86 register contracts (callers rely on x0/x1/x2 surviving). The
// exported _sb_* wrappers zero-extend u32 arguments, call the body, x0 = x9.
// x86 32-bit ops are w-register ops (they zero-extend the same way).
// ============================================================================

#include "scheduler_abi.h"

    .text

// rep movsb / movsd / stosb: count x3, dst x0, src x1, byte w9 (x0/x1 advance)
.macro REP_MOVSB
    cbz     x3, 8f
7:  ldrb    w12, [x1], #1
    strb    w12, [x0], #1
    subs    x3, x3, #1
    b.ne    7b
8:
.endm
.macro REP_MOVSD
    cbz     x3, 8f
7:  ldr     w12, [x1], #4
    str     w12, [x0], #4
    subs    x3, x3, #1
    b.ne    7b
8:
.endm
.macro REP_STOSB
    cbz     x3, 8f
7:  strb    w9, [x0], #1
    subs    x3, x3, #1
    b.ne    7b
8:
.endm
// inc/dec of a u32 / u64 in memory at [base + idx << sh]
.macro INC32 base, idx, sh
    add     x12, \base, \idx, lsl #\sh
    ldr     w13, [x12]
    add     w13, w13, #1
    str     w13, [x12]
.endm
.macro DEC32 base, idx, sh             // flags: result == 0 -> eq
    add     x12, \base, \idx, lsl #\sh
    ldr     w13, [x12]
    subs    w13, w13, #1
    str     w13, [x12]
.endm
.macro INCVER row                      // inc qword [row + seq.version]
    ldr     x12, [\row, #SEQ_VERSION]
    add     x12, x12, #1
    str     x12, [\row, #SEQ_VERSION]
.endm
.macro CHKSLOT reg, fail               // reg >= arena.slots -> fail
    ldr     w12, [x0, #A_SLOTS]
    cmp     \reg, w12
    b.hs    \fail
.endm
.macro PUSHLR
    str     x30, [sp, #-16]!
.endm
.macro POPLR
    ldr     x30, [sp], #16
.endm

// ---------------------------------------------------------------------------
// sb_create(blocks, slots, max_tokens, bytes_per_kv, cache_nodes) -> arena* or NULL
// The arena header is built on the stack with region offsets, then copied to
// the start of one anonymous mapping and relocated.
// ---------------------------------------------------------------------------
    .globl  _sb_create
    .p2align 2
_sb_create:
    mov     w0, w0
    mov     w1, w1
    mov     w2, w2
    mov     w3, w3
    mov     w4, w4
    mov     w12, #(1 << 20)
    cbz     w0, Lcr_bad
    cmp     w0, w12
    b.hi    Lcr_bad
    cbz     w1, Lcr_bad
    mov     w13, #65536
    cmp     w1, w13
    b.hi    Lcr_bad
    cbz     w2, Lcr_bad
    cmp     w2, w12
    b.hi    Lcr_bad
    cbz     w3, Lcr_bad
    cmp     w3, w12
    b.hi    Lcr_bad
    cmp     w4, w12
    b.hi    Lcr_bad
    sub     sp, sp, #(ARENA_SIZE + 16)
    stp     x29, x30, [sp, #ARENA_SIZE]
    add     x29, sp, #ARENA_SIZE
    str     w0, [sp, #A_BLOCKS]
    str     w0, [sp, #A_NFREE]
    str     w1, [sp, #A_SLOTS]
    str     w2, [sp, #A_LIMIT]
    str     w3, [sp, #A_STRIDE]
    str     w4, [sp, #A_NODES]
    str     w4, [sp, #A_NODEFREE]
    add     w2, w2, #15
    lsr     w2, w2, #4
    str     w2, [sp, #A_PITCH]
    mov     x9, #ARENA_SIZE
    str     x9, [sp, #A_LASTUSED]       // REGION last_used, blocks, 8
    add     x9, x9, x0, lsl #3
    str     x9, [sp, #A_ROWS]           // REGION rows, slots, seq_size
    mov     x12, #SEQ_SIZE
    madd    x9, x1, x12, x9
    str     x9, [sp, #A_TREE]           // REGION tree, nodes + 1, radix_size
    add     x10, x4, #1
    add     x9, x9, x10, lsl #5
    str     x9, [sp, #A_TABLES]         // REGION tables, pitch * slots, 4
    mul     x2, x2, x1
    add     x9, x9, x2, lsl #2
    str     x9, [sp, #A_STACK]          // REGION stack / refs / cache_refs, blocks, 4
    add     x9, x9, x0, lsl #2
    str     x9, [sp, #A_REFS]
    add     x9, x9, x0, lsl #2
    str     x9, [sp, #A_CACHEREFS]
    add     x9, x9, x0, lsl #2
    str     x9, [sp, #A_TOKENS]         // REGION tokens, blocks, 64
    add     x9, x9, x0, lsl #6
    str     x9, [sp, #A_KV]             // kv: blocks * 16 * stride
    lsl     x10, x0, #4
    mul     x10, x10, x3
    add     x9, x9, x10
    str     x9, [sp, #A_BYTES]
    mov     x1, x9                      // mmap(0, bytes, RW, MAP_ANON|MAP_PRIVATE, -1, 0)
    mov     x0, #0
    mov     w2, #3
    mov     w3, #0x1002
    mov     w4, #-1
    mov     x5, #0
    bl      _mmap
    cmn     x0, #1
    b.eq    Lcr_map_fail
    mov     x10, x0
    mov     x12, #0                     // copy the header
1:  ldr     x13, [sp, x12]
    str     x13, [x10, x12]
    add     x12, x12, #8
    cmp     x12, #ARENA_SIZE
    b.lo    1b
    str     wzr, [x10, #A_CURSOR]
    str     xzr, [x10, #A_CLOCK]
    str     wzr, [x10, #A_NODETOP]
    mov     x12, #A_STACK               // .reloc: region offsets -> pointers
2:  ldr     x13, [x10, x12]
    add     x13, x13, x10
    str     x13, [x10, x12]
    add     x12, x12, #8
    cmp     x12, #ARENA_SIZE
    b.lo    2b
    ldr     x3, [x10, #A_STACK]         // .free: stack[i] = i
    ldr     w2, [x10, #A_BLOCKS]
3:  subs    w2, w2, #1
    str     w2, [x3, x2, lsl #2]
    b.ne    3b
    ldr     x3, [x10, #A_TREE]          // .nodes: free list 1 -> 2 -> .. -> nodes -> 0
    ldr     w2, [x10, #A_NODES]
    cbz     w2, Lcr_ok
    mov     w12, #1
    str     w12, [x10, #A_NODETOP]
    ldr     w13, [x10, #A_NODES]
4:  lsl     x9, x2, #5
    add     w1, w2, #1
    cmp     w2, w13
    csel    w1, wzr, w1, eq
    add     x12, x3, x9
    str     w1, [x12, #R_NEXT]
    subs    w2, w2, #1
    b.ne    4b
Lcr_ok:
    mov     x0, x10
    ldp     x29, x30, [sp, #ARENA_SIZE]
    add     sp, sp, #(ARENA_SIZE + 16)
    ret
Lcr_map_fail:
    ldp     x29, x30, [sp, #ARENA_SIZE]
    add     sp, sp, #(ARENA_SIZE + 16)
Lcr_bad:
    mov     x0, #0
    ret

// sb_destroy(arena) -> munmap result
    .globl  _sb_destroy
    .p2align 2
_sb_destroy:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    ldr     x1, [x0, #A_BYTES]
    bl      _munmap
    sxtw    x0, w0
    ldp     x29, x30, [sp], #16
    ret

// ---------------------------------------------------------------------------
// Internal address helpers. w1 = slot. x9 = block / node ID for node_addr.
// ---------------------------------------------------------------------------
Lrow_addr:                              // x9 = &rows[slot]
    mov     w12, #SEQ_SIZE
    umull   x9, w1, w12
    ldr     x12, [x0, #A_ROWS]
    add     x9, x9, x12
    ret
Ltable_addr:                            // x9 = &tables[slot * pitch]  (clobbers x10)
    mov     w1, w1
    ldr     w9, [x0, #A_PITCH]
    mul     x9, x9, x1
    ldr     x10, [x0, #A_TABLES]
    add     x9, x10, x9, lsl #2
    ret
Lnode_addr:                             // x9 = &tree[x9]
    ldr     x12, [x0, #A_TREE]
    add     x9, x12, x9, lsl #5
    ret
// w2 = valid position -> x9 physical token index (clobbers x3, x10, w2)
Lphysical_token:
    PUSHLR
    bl      Ltable_addr
    lsr     w3, w2, #4
    ldr     w9, [x9, x3, lsl #2]
    lsl     w9, w9, #4
    and     w2, w2, #15
    add     w9, w9, w2
    POPLR
    ret

Lsb_length:
    CHKSLOT w1, Linvalid
    PUSHLR
    bl      Lrow_addr
    POPLR
    ldr     w9, [x9, #SEQ_LEN]
    ret
Lsb_free_blocks:
    ldr     w9, [x0, #A_NFREE]
    ret
Lsb_token:
    PUSHLR
    bl      Lsb_length
    cmp     w2, w9
    b.hs    9f
    CHKSLOT w1, 9f
    bl      Lphysical_token
    ldr     x10, [x0, #A_TOKENS]
    ldr     w9, [x10, x9, lsl #2]
    POPLR
    ret
9:  POPLR
    b       Linvalid
Lsb_kv:
    PUSHLR
    bl      Lsb_length
    cmp     w2, w9
    b.hs    9f
    CHKSLOT w1, 9f
    bl      Lphysical_token
    ldr     w3, [x0, #A_STRIDE]
    mul     x9, x9, x3
    ldr     x12, [x0, #A_KV]
    add     x9, x9, x12
    POPLR
    ret
9:  mov     x9, #0
    POPLR
    ret
Linvalid:
    mov     x9, #SB_INVALID
    ret

// Internal: take / drop an owning reference to physical page w9.
Lretain:                                // clobbers x10, x12, x13
    ldr     x10, [x0, #A_REFS]
    INC32   x10, x9, 2
    ret
Ldrop:                                  // clobbers x3, x10, x12, x13
    ldr     x10, [x0, #A_REFS]
    DEC32   x10, x9, 2
    b.ne    1f
    ldr     x10, [x0, #A_STACK]
    ldr     w3, [x0, #A_NFREE]
    str     w9, [x10, x3, lsl #2]
    add     w3, w3, #1
    str     w3, [x0, #A_NFREE]
1:  ret
Ltake:                                  // w9 = page popped and retained
    ldr     w13, [x0, #A_NFREE]
    sub     w13, w13, #1
    str     w13, [x0, #A_NFREE]
    mov     w9, w13
    ldr     x10, [x0, #A_STACK]
    ldr     w9, [x10, x9, lsl #2]
    b       Lretain

// ---------------------------------------------------------------------------
// sb_extend(arena, slot, u32 *ids, byte *kv_or_null, count).
// Reserve capacity for the entire append before modifying the slot.
// locals: [sp] table, [sp+8] pages needed, [sp+12] cow flag, [sp+16] old page
// ---------------------------------------------------------------------------
Lsb_extend:
    CHKSLOT w1, Linvalid
    cbz     w4, Lext_empty
    cbz     x2, Linvalid
    sub     sp, sp, #112
    stp     x19, x20, [sp, #48]
    stp     x21, x22, [sp, #64]
    stp     x23, x24, [sp, #80]
    stp     x29, x30, [sp, #96]
    mov     x19, x0
    mov     x21, x2
    mov     x22, x3
    mov     w23, w4
    bl      Lrow_addr
    mov     x20, x9
    ldr     w24, [x9, #SEQ_LEN]
    bl      Ltable_addr
    str     x9, [sp]
    add     x9, x24, x23                // lea rax,[r15+r14]
    ldr     w3, [x19, #A_LIMIT]
    cmp     x9, x3
    b.hi    Lext_bad
    add     w9, w9, #15
    lsr     w9, w9, #4
    add     w3, w24, #15
    lsr     w3, w3, #4
    sub     w9, w9, w3
    str     w9, [sp, #8]
    str     wzr, [sp, #12]
    tst     w24, #15
    b.eq    Lext_space
    lsr     w3, w24, #4
    ldr     x10, [sp]
    ldr     w9, [x10, x3, lsl #2]
    ldr     x10, [x0, #A_REFS]
    ldr     w12, [x10, x9, lsl #2]
    cmp     w12, #1
    b.eq    Lext_space
    str     w9, [sp, #16]
    ldr     w12, [sp, #8]
    add     w12, w12, #1
    str     w12, [sp, #8]
    mov     w12, #1
    str     w12, [sp, #12]
Lext_space:
    ldr     w9, [sp, #8]
    ldr     w12, [x19, #A_NFREE]
    cmp     w12, w9
    b.hs    Lext_reserved
    mov     x0, x19
    mov     w1, #0
    bl      Levict_leaf
    cbnz    w9, Lext_space
    mov     x9, #SB_FULL
    b       Lext_out
Lext_reserved:
    ldr     w12, [sp, #12]
    cbz     w12, Lext_loop
    mov     x0, x19                     // copy-on-write of the shared partial tail
    bl      Ltake
    lsr     w2, w24, #4
    ldr     x10, [sp]
    str     w9, [x10, x2, lsl #2]
    lsl     w9, w9, #4
    ldr     w2, [sp, #16]
    lsl     w2, w2, #4
    ldr     x10, [x19, #A_TOKENS]
    add     x0, x10, x9, lsl #2
    add     x1, x10, x2, lsl #2
    and     w3, w24, #15
    mov     w4, w3
    REP_MOVSD
    ldr     w3, [x19, #A_STRIDE]
    mul     x9, x9, x3
    mul     x2, x2, x3
    mul     x3, x3, x4
    ldr     x10, [x19, #A_KV]
    add     x0, x10, x9
    add     x1, x10, x2
    REP_MOVSB
    mov     x0, x19
    ldr     w9, [sp, #16]
    bl      Ldrop
Lext_loop:
    lsr     w2, w24, #4
    ldr     x5, [sp]
    tst     w24, #15
    b.ne    Lext_exists
    mov     x0, x19
    bl      Ltake
    str     w9, [x5, x2, lsl #2]
Lext_exists:
    ldr     w9, [x5, x2, lsl #2]
    lsl     w9, w9, #4
    and     w2, w24, #15
    add     w9, w9, w2
    ldr     x10, [x19, #A_TOKENS]
    ldr     w2, [x21]
    str     w2, [x10, x9, lsl #2]
    add     x21, x21, #4
    ldr     w3, [x19, #A_STRIDE]
    mul     x9, x9, x3
    ldr     x0, [x19, #A_KV]
    add     x0, x0, x9
    cbz     x22, Lext_zero
    mov     x1, x22
    add     x22, x22, x3
    REP_MOVSB
    b       Lext_advance
Lext_zero:
    mov     w9, #0
    REP_STOSB
Lext_advance:
    add     w24, w24, #1
    subs    w23, w23, #1
    b.ne    Lext_loop
    str     w24, [x20, #SEQ_LEN]
    INCVER  x20
    mov     x9, #0
    b       Lext_out
Lext_bad:
    mov     x9, #SB_INVALID
Lext_out:
    mov     x0, x19                     // (x86 leaves rdi changed; callers reload)
    ldp     x19, x20, [sp, #48]
    ldp     x21, x22, [sp, #64]
    ldp     x23, x24, [sp, #80]
    ldp     x29, x30, [sp, #96]
    add     sp, sp, #112
    ret
Lext_empty:
    mov     x9, #0
    ret

// sb_truncate(arena, slot, length). Partial tails are fenced by seq.len.
Lsb_truncate:
    CHKSLOT w1, Linvalid
    PUSHLR
    bl      Lrow_addr
    ldr     w12, [x9, #SEQ_LEN]
    cmp     w2, w12
    b.hi    Ltr_inv
    b.eq    Ltr_ok
    ldr     w4, [x9, #SEQ_LEN]
    str     w2, [x9, #SEQ_LEN]
    INCVER  x9
    add     w4, w4, #15
    lsr     w4, w4, #4
    add     w5, w2, #15
    lsr     w5, w5, #4
    bl      Ltable_addr
    mov     x11, x9
Ltr_loop:
    cmp     w4, w5
    b.ls    Ltr_ok
    sub     w4, w4, #1
    ldr     w9, [x11, x4, lsl #2]
    bl      Ldrop
    b       Ltr_loop
Ltr_ok:
    mov     x9, #0
    POPLR
    ret
Ltr_inv:
    POPLR
    b       Linvalid

// sb_clone(arena, dst, src, count) replaces dst with a pinned prefix of src.
// Validating the source before releasing dst makes replacement atomic.
Lsb_clone:
    CHKSLOT w1, Linvalid
    CHKSLOT w2, Linvalid
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     w19, w1
    mov     w20, w2
    mov     w21, w3
    mov     w1, w20
    bl      Lsb_length
    cmp     w21, w9
    b.hi    Lcl_bad
    mov     w1, w19
    mov     w2, w21
    cmp     w19, w20
    b.eq    Lcl_trunc
    mov     w2, #0
Lcl_trunc:
    bl      Lsb_truncate
    cmp     w19, w20
    b.eq    Lcl_done
    mov     w1, w20
    bl      Ltable_addr
    mov     x22, x9
    mov     w1, w19
    bl      Ltable_addr
    mov     x11, x9
    add     w5, w21, #15
    lsr     w5, w5, #4
    mov     w2, #0
Lcl_copy:
    cmp     w2, w5
    b.hs    Lcl_length
    ldr     w9, [x22, x2, lsl #2]
    bl      Lretain
    str     w9, [x11, x2, lsl #2]
    add     w2, w2, #1
    b       Lcl_copy
Lcl_length:
    bl      Lrow_addr
    str     w21, [x9, #SEQ_LEN]
    INCVER  x9
    mov     x9, #0
    b       Lcl_done
Lcl_bad:
    mov     x9, #SB_INVALID
Lcl_done:
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// radix.inc — each radix edge spans 1..16 tokens and ends at or before a page
// boundary. The backing physical page contains the entire prefix within that
// page; sibling suffixes can diverge inside the same logical page.
// ============================================================================

// edge_compare(arena, w1 parent, x2 ids at parent.depth, w3 remaining)
// -> w9 child (0 for miss), w2 matching token count on that edge.
// Clobbers x1, x4, x5, x10, x11.
Ledge_compare:
    PUSHLR
    mov     w9, w1
    bl      Lnode_addr
    ldr     w4, [x9, #R_DEPTH]
    ldr     w5, [x9, #R_CHILD]
    mov     x11, x2
Lec_sibling:
    cbz     w5, Lec_miss
    mov     w9, w5
    bl      Lnode_addr
    ldr     w2, [x9, #R_PHYS]
    lsl     w2, w2, #4
    and     w1, w4, #15
    add     w2, w2, w1
    ldr     x10, [x0, #A_TOKENS]
    add     x10, x10, x2, lsl #2
    ldr     w2, [x11]
    ldr     w12, [x10]
    cmp     w2, w12
    b.eq    Lec_found
    ldr     w5, [x9, #R_NEXT]
    b       Lec_sibling
Lec_found:
    ldr     w1, [x9, #R_DEPTH]
    sub     w1, w1, w4
    cmp     w1, w3
    csel    w1, w3, w1, hi
    mov     w2, #1
Lec_compare:
    cmp     w2, w1
    b.hs    Lec_hit
    ldr     w9, [x11, x2, lsl #2]
    ldr     w12, [x10, x2, lsl #2]
    cmp     w9, w12
    b.ne    Lec_hit
    add     w2, w2, #1
    b       Lec_compare
Lec_hit:
    mov     w9, w5
    bl      Lnode_addr
    bl      Ltouch_node
    mov     w9, w5
    POPLR
    ret
Lec_miss:
    mov     w9, #0
    mov     w2, #0
    POPLR
    ret

// A physical page may back several compressed edges after a split. Touch the
// page on any edge hit so trimming a cold suffix cannot evict a hot page.
// x9 = node address. Clobbers x4, x10, x11.
Ltouch_node:
    ldr     x10, [x0, #A_CLOCK]
    add     x10, x10, #1
    str     x10, [x0, #A_CLOCK]
    str     x10, [x9, #R_TOUCHED]
    ldr     w11, [x9, #R_PHYS]
    ldr     x4, [x0, #A_LASTUSED]
    str     x10, [x4, x11, lsl #3]
    ret

// new_node(arena, w1 parent, w2 depth, w3 physical page) -> w9 node ID.
// Requires capacity. Clobbers x4, x5, x10, x11.
Lnew_node:
    PUSHLR
    ldr     w9, [x0, #A_NODETOP]
    mov     w5, w9
    bl      Lnode_addr
    ldr     w4, [x9, #R_NEXT]
    str     w4, [x0, #A_NODETOP]
    ldr     w12, [x0, #A_NODEFREE]
    sub     w12, w12, #1
    str     w12, [x0, #A_NODEFREE]
    str     w1, [x9, #R_PARENT]
    str     wzr, [x9, #R_CHILD]
    str     w2, [x9, #R_DEPTH]
    str     w3, [x9, #R_PHYS]
    mov     w12, #1
    str     w12, [x9, #R_USED]
    bl      Ltouch_node
    mov     x11, x9
    mov     w9, w1
    bl      Lnode_addr
    ldr     w4, [x9, #R_CHILD]
    str     w4, [x11, #R_NEXT]
    str     w5, [x9, #R_CHILD]
    mov     w9, w3
    bl      Lretain
    ldr     x10, [x0, #A_CACHEREFS]
    INC32   x10, x9, 2
    mov     w9, w5
    POPLR
    ret

// Remove node w1 from its parent's linked child list, preserving its subtree.
// Clobbers x4, x10.
Lunlink_node:
    PUSHLR
    mov     w9, w1
    bl      Lnode_addr
    ldr     w4, [x9, #R_NEXT]
    ldr     w9, [x9, #R_PARENT]
    bl      Lnode_addr
    add     x10, x9, #R_CHILD
Lun_search:
    ldr     w9, [x10]
    cmp     w9, w1
    b.eq    Lun_unlink
    bl      Lnode_addr
    add     x10, x9, #R_NEXT
    b       Lun_search
Lun_unlink:
    str     w4, [x10]
    POPLR
    ret

// evict_leaf(arena, w1 protected_node) -> w9 = 1 if one edge was removed.
// Never detach live slots' physical pages or ancestors of retained paths.
// Clobbers x1-x5, x10, x11.
Levict_leaf:
    stp     x19, x20, [sp, #-32]!
    stp     x29, x30, [sp, #16]
    mov     w20, w1
    mov     x11, #-1                    // oldest physical page
    mov     x5, #-1                     // oldest edge within that page
    mov     w19, #0
    ldr     w2, [x0, #A_NODES]
Lev_scan:
    cbz     w2, Lev_selected
    cmp     w2, w20
    b.eq    Lev_next
    mov     w9, w2
    bl      Lnode_addr
    ldr     w12, [x9, #R_USED]
    cbz     w12, Lev_next
    ldr     w12, [x9, #R_CHILD]
    cbnz    w12, Lev_next
    ldr     w3, [x9, #R_PHYS]
    ldr     x10, [x0, #A_REFS]
    ldr     w1, [x10, x3, lsl #2]
    ldr     x10, [x0, #A_CACHEREFS]
    ldr     w12, [x10, x3, lsl #2]
    cmp     w1, w12
    b.ne    Lev_next
    ldr     x10, [x0, #A_LASTUSED]
    ldr     x10, [x10, x3, lsl #3]
    cmp     x10, x11
    b.hi    Lev_next
    b.lo    Lev_older
    ldr     x12, [x9, #R_TOUCHED]
    cmp     x5, x12
    b.ls    Lev_next
Lev_older:
    mov     x11, x10
    ldr     x5, [x9, #R_TOUCHED]
    mov     w19, w2
Lev_next:
    sub     w2, w2, #1
    b       Lev_scan
Lev_selected:
    cbz     w19, Lev_done
    mov     w1, w19
    bl      Lunlink_node
    mov     w9, w19
    bl      Lnode_addr
    str     wzr, [x9, #R_USED]
    ldr     w3, [x0, #A_NODETOP]
    str     w3, [x9, #R_NEXT]
    str     w19, [x0, #A_NODETOP]
    ldr     w12, [x0, #A_NODEFREE]
    add     w12, w12, #1
    str     w12, [x0, #A_NODEFREE]
    ldr     w9, [x9, #R_PHYS]
    ldr     x10, [x0, #A_CACHEREFS]
    DEC32   x10, x9, 2
    bl      Ldrop
Lev_done:
    cmp     w19, #0
    cset    w9, ne
    ldp     x29, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// sb_evict(arena) -> 1 physical page reclaimed, 0 when no eligible leaf remains.
Lsb_evict:
    stp     x19, x30, [sp, #-16]!
    ldr     w19, [x0, #A_NFREE]
Lse_loop:
    mov     w1, #0
    bl      Levict_leaf
    cbz     w9, Lse_done
    ldr     w12, [x0, #A_NFREE]
    cmp     w19, w12
    b.eq    Lse_loop
Lse_done:
    ldp     x19, x30, [sp], #16
    ret

// sb_publish(arena, slot) -> cached prefix length. A full pinned tree may
// retain only a prefix. Insertion never disturbs that slot.
// x19 arena, x20 input page, x21 table, w22 parent, w23 matched, w24 length;
// [sp] matched child
Lsb_publish:
    CHKSLOT w1, Linvalid
    sub     sp, sp, #80
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x29, x30, [sp, #64]
    mov     x19, x0
    bl      Lrow_addr
    ldr     w24, [x9, #SEQ_LEN]
    bl      Ltable_addr
    mov     x21, x9
    mov     w22, #0                     // current parent
    mov     w23, #0                     // matched prefix length
Lpb_walk:
    cmp     w23, w24
    b.hs    Lpb_done
    lsr     w9, w23, #4
    ldr     w20, [x21, x9, lsl #2]      // input physical page
    lsl     w9, w20, #4
    and     w3, w23, #15
    add     w9, w9, w3
    ldr     x2, [x19, #A_TOKENS]
    add     x2, x2, x9, lsl #2
    sub     w3, w24, w23
    mov     x0, x19
    mov     w1, w22
    bl      Ledge_compare
    cbz     w9, Lpb_insert
    str     w9, [sp]                    // matched child
    add     w23, w23, w2
    bl      Lnode_addr
    cmp     w23, w24                    // may end in the middle of an existing edge
    b.eq    Lpb_done
    ldr     w12, [x9, #R_DEPTH]
    cmp     w23, w12
    b.ne    Lpb_split
    ldr     w22, [sp]
    b       Lpb_walk
Lpb_split:
    // The existing child needs a new parent at the point of divergence.
    ldr     w12, [x19, #A_NODEFREE]
    cbnz    w12, Lpb_split_room
    ldr     w1, [sp]
    bl      Levict_leaf
    cbz     w9, Lpb_done
Lpb_split_room:
    ldr     w1, [sp]
    bl      Lunlink_node
    ldr     w9, [sp]
    bl      Lnode_addr
    ldr     w3, [x9, #R_PHYS]
    mov     w2, w23
    mov     w1, w22
    bl      Lnew_node
    mov     w22, w9
    bl      Lnode_addr
    ldr     w2, [sp]
    str     w2, [x9, #R_CHILD]
    mov     w9, w2
    bl      Lnode_addr
    str     w22, [x9, #R_PARENT]
    str     wzr, [x9, #R_NEXT]
Lpb_insert:
    ldr     w12, [x19, #A_NODEFREE]
    cbnz    w12, Lpb_room
    mov     w1, w22
    bl      Levict_leaf
    cbz     w9, Lpb_done
Lpb_room:
    // A mismatch stays inside the current physical page.
    orr     w2, w23, #15
    add     w2, w2, #1
    cmp     w2, w24
    csel    w2, w24, w2, hi
    mov     w23, w2
    mov     w3, w20
    mov     w1, w22
    bl      Lnew_node
    mov     w22, w9
    b       Lpb_walk
Lpb_done:
    mov     w9, w23
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp, #64]
    add     sp, sp, #80
    ret

// sb_match(arena, empty_dst, ids, count) -> longest cached prefix length.
// Take exactly one reference per logical page, even across split edges.
// [sp] row of dst
Lsb_match:
    CHKSLOT w1, Linvalid
    ldr     w12, [x0, #A_LIMIT]
    cmp     w3, w12
    b.hi    Linvalid
    cbz     w3, Lma_valid
    cbz     x2, Linvalid
Lma_valid:
    PUSHLR
    bl      Lrow_addr
    POPLR
    ldr     w12, [x9, #SEQ_LEN]
    cbnz    w12, Linvalid
    sub     sp, sp, #80
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x29, x30, [sp, #64]
    str     x9, [sp]
    mov     x19, x0
    mov     x20, x2
    mov     w24, w3
    bl      Ltable_addr
    mov     x21, x9
    mov     w22, #0
    mov     w23, #0
Lma_walk:
    cmp     w23, w24
    b.hs    Lma_done
    sub     w3, w24, w23
    add     x2, x20, x23, lsl #2
    mov     w1, w22
    bl      Ledge_compare
    cbz     w9, Lma_done
    mov     w22, w9
    bl      Lnode_addr
    ldr     w11, [x9, #R_PHYS]
    lsr     w5, w23, #4
    tst     w23, #15
    b.eq    Lma_pin
    ldr     w9, [x21, x5, lsl #2]
    cmp     w9, w11
    b.eq    Lma_advance
    bl      Ldrop
Lma_pin:
    mov     w9, w11
    bl      Lretain
    str     w9, [x21, x5, lsl #2]
Lma_advance:
    add     w23, w23, w2
    mov     w9, w22
    bl      Lnode_addr
    ldr     w12, [x9, #R_DEPTH]
    cmp     w23, w12
    b.eq    Lma_walk
Lma_done:
    ldr     x9, [sp]
    str     w23, [x9, #SEQ_LEN]
    INCVER  x9
    mov     w9, w23
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x29, x30, [sp, #64]
    add     sp, sp, #80
    ret

// ============================================================================
// batch.inc
// ============================================================================

// sb_admit(arena, slot, prompt_length, decode_steps). A restored prefix may
// already occupy this slot. Budgets are absolute after admission.
Lsb_admit:
    CHKSLOT w1, Linvalid
    PUSHLR
    bl      Lrow_addr
    POPLR
    ldr     w12, [x9, #SEQ_ACTIVE]
    cbnz    w12, Linvalid
    ldr     w12, [x9, #SEQ_LEN]
    cmp     w2, w12
    b.lo    Linvalid
    adds    w3, w3, w2
    b.cs    Linvalid
    ldr     w12, [x0, #A_LIMIT]
    cmp     w3, w12
    b.hi    Linvalid
    str     w2, [x9, #SEQ_PROMPT]
    str     w3, [x9, #SEQ_END]
    ldr     w12, [x9, #SEQ_LEN]
    cmp     w3, w12
    cset    w12, ne
    strb    w12, [x9, #SEQ_ACTIVE]
    INCVER  x9
    mov     x9, #0
    ret

// sb_plan(arena, out_work, row_capacity, token_budget, prefill_chunk)
// -> number of rows. Each visited slot appears at most once. Advance the scan
// cursor past the last emitted slot so a large prefill cannot starve other
// slots when budget is smaller than the active set.
Lsb_plan:
    cbz     w4, Linvalid
    cbz     w2, Lpl_empty
    cbz     w3, Lpl_empty
    cbz     x1, Linvalid
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x29, x30, [sp, #32]
    mov     x19, x1
    mov     w20, w2
    mov     w21, w3
    ldr     w22, [x0, #A_SLOTS]
    ldr     w5, [x0, #A_CURSOR]
    mov     w11, #0
Lpl_scan:
    mov     w1, w5
    add     w5, w5, #1
    ldr     w12, [x0, #A_SLOTS]
    cmp     w5, w12
    b.lo    Lpl_position
    mov     w5, #0
Lpl_position:
    bl      Lrow_addr
    ldr     w12, [x9, #SEQ_ACTIVE]
    cbz     w12, Lpl_next
    ldr     w3, [x9, #SEQ_LEN]
    ldr     w12, [x9, #SEQ_END]
    cmp     w3, w12
    b.hs    Lpl_next
    ldr     w2, [x9, #SEQ_PROMPT]
    subs    w2, w2, w3
    b.ls    Lpl_decode
    cmp     w2, w4
    csel    w2, w4, w2, hi
    cmp     w2, w21
    csel    w2, w21, w2, hi
    mov     w12, #SB_PREFILL
    str     w12, [x19, #W_KIND]
    b       Lpl_emit
Lpl_decode:
    mov     w2, #1
    mov     w12, #SB_DECODE
    str     w12, [x19, #W_KIND]
Lpl_emit:
    str     w1, [x19, #W_SLOT]
    str     w3, [x19, #W_POS]
    str     w2, [x19, #W_COUNT]
    ldr     x9, [x9, #SEQ_VERSION]
    str     x9, [x19, #W_VERSION]
    str     w5, [x0, #A_CURSOR]
    add     x19, x19, #WORK_SIZE
    add     w11, w11, #1
    subs    w21, w21, w2
    b.eq    Lpl_done
    cmp     w11, w20
    b.eq    Lpl_done
Lpl_next:
    subs    w22, w22, #1
    b.ne    Lpl_scan
Lpl_done:
    mov     w9, w11
    ldp     x29, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret
Lpl_empty:
    mov     x9, #0
    ret

// sb_complete(arena, work*, token_ids, kv_or_null) -> 0 or a negative error.
// A failed reservation leaves work retryable. A stale completion changes nothing.
Lsb_complete:
    cbz     x1, Linvalid
    mov     x11, x1
    ldr     w1, [x11, #W_SLOT]
    CHKSLOT w1, Linvalid
    PUSHLR
    bl      Lrow_addr
    POPLR
    ldr     w12, [x9, #SEQ_ACTIVE]
    cbz     w12, Linvalid
    ldr     x5, [x11, #W_VERSION]
    ldr     x12, [x9, #SEQ_VERSION]
    cmp     x12, x5
    b.ne    Linvalid
    ldr     w5, [x9, #SEQ_LEN]
    ldr     w12, [x11, #W_POS]
    cmp     w12, w5
    b.ne    Linvalid
    ldr     w4, [x11, #W_COUNT]
    cbz     w4, Linvalid
    ldr     w12, [x9, #SEQ_PROMPT]
    cmp     w5, w12
    b.hs    Lco_decode
    ldr     w12, [x11, #W_KIND]
    cmp     w12, #SB_PREFILL
    b.ne    Linvalid
    adds    w5, w5, w4
    b.cs    Linvalid
    ldr     w12, [x9, #SEQ_PROMPT]
    cmp     w5, w12
    b.hi    Linvalid
    b       Lco_append
Lco_decode:
    ldr     w12, [x11, #W_KIND]
    cmp     w12, #SB_DECODE
    b.ne    Linvalid
    cmp     w4, #1
    b.ne    Linvalid
    ldr     w12, [x9, #SEQ_END]
    cmp     w5, w12
    b.hs    Linvalid
Lco_append:
    stp     x9, x30, [sp, #-16]!        // push rax
    bl      Lsb_extend
    ldp     x2, x30, [sp], #16          // pop rdx
    cbnz    x9, Lco_done
    ldr     w3, [x2, #SEQ_LEN]
    ldr     w12, [x2, #SEQ_END]
    cmp     w3, w12
    b.lo    Lco_done
    str     wzr, [x2, #SEQ_ACTIVE]
Lco_done:
    ret

// sb_release(arena, slot) cancels / finishes a request and releases all KV.
Lsb_release:
    CHKSLOT w1, Linvalid
    PUSHLR
    bl      Lrow_addr
    POPLR
    str     wzr, [x9, #SEQ_ACTIVE]
    INCVER  x9
    mov     w2, #0
    b       Lsb_truncate

// ============================================================================
// verify.inc
// ============================================================================

// A verifier may stage KV beyond the committed cursor. Check the accepted
// range before publishing it for a scheduled slot. w2 = base, w3 = end.
// -> x15 = 1 (x86 CF) when invalid.
Lverify_window:
    PUSHLR
    bl      Lrow_addr
    POPLR
    ldr     w12, [x9, #SEQ_ACTIVE]
    cbz     w12, 1f
    ldr     w12, [x9, #SEQ_PROMPT]
    cmp     w2, w12
    b.lo    2f
    ldr     w12, [x9, #SEQ_END]
    cmp     w3, w12
    b.hi    2f
1:  mov     x15, #0
    ret
2:  mov     x15, #1
    ret

// w1 = slot. Unscheduled rows have no admission to retire.
Lretire_verified:
    PUSHLR
    bl      Lrow_addr
    POPLR
    ldr     w3, [x9, #SEQ_LEN]
    ldr     w12, [x9, #SEQ_END]
    cmp     w3, w12
    b.lo    1f
    str     wzr, [x9, #SEQ_ACTIVE]
1:  ret

// sb_verify_tree(arena, dst, base, tree_draft*, verdict*) -> 0 or SB_INVALID.
// Target model has evaluated every candidate branch. Its KV lives in branch
// slots; dst may already contain an optimistic suffix. Adopt only a path
// whose proposals equal the target argmax at every preceding node.
// locals: [sp] verdict, [sp+8] accepted, [sp+12] source slot, [sp+16] path
// node, [sp+20] end, [sp+24] token
Lsb_verify_tree:
    CHKSLOT w1, Linvalid
    cbz     x3, Linvalid
    cbz     x4, Linvalid
    sub     sp, sp, #96
    stp     x19, x20, [sp, #32]
    stp     x21, x22, [sp, #48]
    stp     x23, x24, [sp, #64]
    stp     x29, x30, [sp, #80]
    mov     x19, x0
    mov     w20, w1
    mov     w21, w2
    str     x4, [sp]
    ldr     x22, [x3, #TD_NODES]
    ldr     w23, [x3, #TD_COUNT]
    ldr     w24, [x3, #TD_ROOTNEXT]
    cbz     w23, Lvt_source
    cbz     x22, Lvt_bad
Lvt_source:
    bl      Lsb_length
    cmp     w21, w9
    b.hi    Lvt_bad
    mov     w5, #NO_PARENT
    str     wzr, [sp, #8]               // accepted count
    str     w20, [sp, #12]              // source selected by latest accepted child
    mov     w3, #0
Lvt_scan:
    cmp     w3, w23
    b.hs    Lvt_validate_path
    mov     w9, w3
    lsl     x9, x9, #4
    add     x9, x9, x22
    ldr     w2, [x9, #C_PARENT]
    cmn     w2, #1                      // NO_PARENT
    b.eq    Lvt_topological
    cmp     w2, w3
    b.hs    Lvt_bad
Lvt_topological:
    ldr     w1, [x9, #C_SLOT]
    ldr     w12, [x19, #A_SLOTS]
    cmp     w1, w12
    b.hs    Lvt_bad
    cmp     w2, w5
    b.ne    Lvt_next
    ldr     w12, [x9, #C_TOKEN]
    cmp     w12, w24
    b.ne    Lvt_next
    mov     w5, w3
    ldr     w12, [sp, #8]
    add     w12, w12, #1
    str     w12, [sp, #8]
    str     w1, [sp, #12]
    ldr     w24, [x9, #C_NEXTID]
Lvt_next:
    add     w3, w3, #1
    b       Lvt_scan
Lvt_validate_path:
    str     w5, [sp, #16]
    ldr     w1, [sp, #12]
    mov     x0, x19
    bl      Lsb_length
    ldr     w2, [sp, #8]
    add     x2, x2, x21
    cmp     x9, x2
    b.lo    Lvt_bad
    str     w2, [sp, #20]
    // Independent slots must represent the same committed token history.
    ldr     w12, [sp, #12]
    cmp     w20, w12
    b.eq    Lvt_ancestors
    mov     w23, #0
Lvt_prefix:
    cmp     w23, w21
    b.hs    Lvt_ancestors
    mov     x0, x19
    mov     w1, w20
    mov     w2, w23
    bl      Lsb_token
    str     w9, [sp, #24]
    ldr     w1, [sp, #12]
    mov     w2, w23
    bl      Lsb_token
    ldr     w12, [sp, #24]
    cmp     w9, w12
    b.ne    Lvt_bad
    add     w23, w23, #1
    b       Lvt_prefix
Lvt_ancestors:
    ldr     w23, [sp, #20]
Lvt_path:
    ldr     w9, [sp, #16]
    cmn     w9, #1
    b.eq    Lvt_commit
    lsl     x9, x9, #4
    add     x9, x9, x22
    ldr     w3, [x9, #C_PARENT]
    str     w3, [sp, #16]
    ldr     w3, [x9, #C_TOKEN]
    str     w3, [sp, #24]
    sub     w23, w23, #1
    ldr     w1, [sp, #12]
    mov     w2, w23
    bl      Lsb_token
    ldr     w12, [sp, #24]
    cmp     w9, w12
    b.ne    Lvt_bad
    b       Lvt_path
Lvt_commit:
    mov     w1, w20
    mov     w2, w21
    ldr     w3, [sp, #20]
    bl      Lverify_window
    cbnz    x15, Lvt_bad
    ldr     w2, [sp, #12]
    bl      Lsb_clone
    mov     w1, w20
    bl      Lretire_verified
    ldr     x4, [sp]
    ldr     w2, [sp, #8]
    str     w2, [x4, #V_ACCEPTED]
    str     w24, [x4, #V_NEXTID]
    str     wzr, [x4, #V_DRAWS]
    mov     x9, #0
    b       Lvt_out
Lvt_bad:
    mov     x9, #SB_INVALID
Lvt_out:
    ldp     x19, x20, [sp, #32]
    ldp     x21, x22, [sp, #48]
    ldp     x23, x24, [sp, #64]
    ldp     x29, x30, [sp, #80]
    add     sp, sp, #96
    ret

// Internal unbiased uniform integer in [0, w3). x19 = sample_draft,
// w24 = consumed random words. x15 = 1 (x86 CF) only on stream exhaustion.
// -> w9 = w2 = value. Clobbers x4, x5.
Lbounded_draw:
    neg     w9, w3
    udiv    w12, w9, w3
    msub    w4, w12, w3, w9             // threshold = 2^32 mod bound
    ldr     x5, [x19, #SD_RANDOM]
1:  ldr     w12, [x19, #SD_NRANDOM]
    cmp     w24, w12
    b.hs    3f
    ldr     w9, [x5, x24, lsl #2]
    add     w24, w24, #1
    cmp     w9, w4
    b.lo    1b
    udiv    w12, w9, w3
    msub    w2, w12, w3, w9
    mov     w9, w2
    mov     x15, #0
    ret
3:  mov     x15, #1
    ret

// sb_verify_sample(arena, dst, base, sample_draft*, verdict*).
// Draws min(1,p[x]/q[x]) exactly with integer masses. On rejection, draw
// from normalized max(p-q,0); on full acceptance, draw the target bonus.
// The count draft IDs & their KV are already staged in dst[base:].
// No state or verdict mutation on invalid inputs or exhausted randomness.
// locals: [sp] arena, [sp+8] dst, [sp+12] base, [sp+16] verdict,
// [sp+24] residual mass, [sp+28] p[x], [sp+32] picked token
Lsb_verify_sample:
    CHKSLOT w1, Linvalid
    cbz     x3, Linvalid
    cbz     x4, Linvalid
    sub     sp, sp, #128
    stp     x19, x20, [sp, #64]
    stp     x21, x22, [sp, #80]
    stp     x23, x24, [sp, #96]
    stp     x29, x30, [sp, #112]
    str     x0, [sp]
    str     w1, [sp, #8]
    str     w2, [sp, #12]
    str     x4, [sp, #16]
    mov     x19, x3
    ldr     w20, [x19, #SD_VOCAB]
    cbz     w20, Lvs_bad
    mov     w12, #(1 << 20)
    cmp     w20, w12
    b.hi    Lvs_bad
    ldr     x21, [x19, #SD_P]
    ldr     x22, [x19, #SD_Q]
    cbz     x21, Lvs_bad
    ldr     w12, [x19, #SD_NRANDOM]
    cbz     w12, Lvs_shape
    ldr     x12, [x19, #SD_RANDOM]
    cbz     x12, Lvs_bad
Lvs_shape:
    bl      Lsb_length
    ldr     w2, [sp, #12]
    ldr     w3, [x19, #SD_COUNT]
    add     x2, x2, x3
    cmp     x9, x2
    b.ne    Lvs_bad
    cbz     w3, Lvs_start
    cbz     x22, Lvs_bad
Lvs_start:
    mov     w23, #0                     // accepted
    mov     w24, #0                     // consumed words
Lvs_step:
    mov     w9, #0
    mov     w2, #0
    mov     x4, #0                      // target mass
    mov     x5, #0                      // draft mass
    mov     x10, #0                     // positive residual mass
    ldr     w12, [x19, #SD_COUNT]
    cmp     w23, w12
    b.eq    Lvs_bonus_total
Lvs_mass:
    ldr     w3, [x21, x9, lsl #2]
    ldr     w2, [x22, x9, lsl #2]
    add     x4, x4, x3
    add     x5, x5, x2
    subs    w3, w3, w2
    b.ls    Lvs_next_mass
    add     x10, x10, x3
Lvs_next_mass:
    add     w9, w9, #1
    cmp     w9, w20
    b.lo    Lvs_mass
    cmp     x4, x5
    b.ne    Lvs_bad
    mov     x9, #0xffffffff
    cmp     x4, x9
    b.hi    Lvs_bad
    str     w10, [sp, #24]
    ldr     x0, [sp]
    ldr     w1, [sp, #8]
    ldr     w2, [sp, #12]
    add     w2, w2, w23
    bl      Lsb_token
    cmp     x9, x20
    b.hs    Lvs_bad
    ldr     w3, [x22, x9, lsl #2]
    cbz     w3, Lvs_bad
    ldr     w2, [x21, x9, lsl #2]
    cmp     w2, w3
    b.hs    Lvs_accept
    str     w2, [sp, #28]
    bl      Lbounded_draw
    cbnz    x15, Lvs_random_fail
    ldr     w12, [sp, #28]
    cmp     w9, w12
    b.hs    Lvs_residual
Lvs_accept:
    add     w23, w23, #1
    add     x21, x21, x20, lsl #2
    add     x22, x22, x20, lsl #2
    b       Lvs_step
Lvs_bonus_total:
    ldr     w3, [x21, x9, lsl #2]
    add     x4, x4, x3
    add     w9, w9, #1
    cmp     w9, w20
    b.lo    Lvs_bonus_total
    cbz     x4, Lvs_bad
    mov     x9, #0xffffffff
    cmp     x4, x9
    b.hi    Lvs_bad
    mov     w3, w4
    mov     x22, #0                     // sample target only
    b       Lvs_sample
Lvs_residual:
    ldr     w3, [sp, #24]
Lvs_sample:
    bl      Lbounded_draw
    cbnz    x15, Lvs_random_fail
    mov     w3, #0
Lvs_pick:
    ldr     w2, [x21, x3, lsl #2]
    cbz     x22, Lvs_bucket
    ldr     w12, [x22, x3, lsl #2]
    subs    w2, w2, w12
    b.ls    Lvs_skip
Lvs_bucket:
    cmp     w9, w2
    b.lo    Lvs_commit
    sub     w9, w9, w2
Lvs_skip:
    add     w3, w3, #1
    b       Lvs_pick
Lvs_commit:
    str     w3, [sp, #32]
    ldr     x0, [sp]
    ldr     w1, [sp, #8]
    ldr     w2, [sp, #12]
    add     w3, w2, w23
    bl      Lverify_window
    cbnz    x15, Lvs_bad
    mov     w2, w3
    bl      Lsb_truncate
    bl      Lretire_verified
    ldr     x4, [sp, #16]
    str     w23, [x4, #V_ACCEPTED]
    ldr     w9, [sp, #32]
    str     w9, [x4, #V_NEXTID]
    str     w24, [x4, #V_DRAWS]
    mov     x9, #0
    b       Lvs_out
Lvs_bad:
    mov     x9, #SB_INVALID
    b       Lvs_out
Lvs_random_fail:
    mov     x9, #SB_RANDOM
Lvs_out:
    ldp     x19, x20, [sp, #64]
    ldp     x21, x22, [sp, #80]
    ldp     x23, x24, [sp, #96]
    ldp     x29, x30, [sp, #112]
    add     sp, sp, #128
    ret

// ============================================================================
// Exported C entry points: zero-extend the u32 arguments (AAPCS64 leaves the
// upper halves unspecified), run the body, return x9 in x0.
// ============================================================================
.macro WRAP name, body, regs:vararg
    .globl  _\name
    .p2align 2
_\name:
    .irp r, \regs
    mov     w\r, w\r
    .endr
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      \body
    mov     x0, x9
    ldp     x29, x30, [sp], #16
    ret
.endm
.macro WRAP0 name, body
    .globl  _\name
    .p2align 2
_\name:
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    bl      \body
    mov     x0, x9
    ldp     x29, x30, [sp], #16
    ret
.endm

    WRAP    sb_extend,        Lsb_extend,        1, 4
    WRAP    sb_truncate,      Lsb_truncate,      1, 2
    WRAP    sb_clone,         Lsb_clone,         1, 2, 3
    WRAP    sb_length,        Lsb_length,        1
    WRAP    sb_token,         Lsb_token,         1, 2
    WRAP    sb_kv,            Lsb_kv,            1, 2
    WRAP0   sb_free_blocks,   Lsb_free_blocks
    WRAP    sb_publish,       Lsb_publish,       1
    WRAP    sb_match,         Lsb_match,         1, 3
    WRAP0   sb_evict,         Lsb_evict
    WRAP    sb_admit,         Lsb_admit,         1, 2, 3
    WRAP    sb_plan,          Lsb_plan,          2, 3, 4
    WRAP0   sb_complete,      Lsb_complete
    WRAP    sb_release,       Lsb_release,       1
    WRAP    sb_verify_tree,   Lsb_verify_tree,   1, 2
    WRAP    sb_verify_sample, Lsb_verify_sample, 1, 2
