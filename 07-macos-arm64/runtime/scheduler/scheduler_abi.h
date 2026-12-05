// scheduler_abi.h — AArch64 / Mach-O port of 00-engine/runtime/scheduler/scheduler_abi.inc.
// Same C ABI and structure layouts as the x86-64 original (tests/ctypes see
// identical records); offsets are the NASM struc offsets.
#ifndef SCHEDULER_ABI_H
#define SCHEDULER_ABI_H

#define BLOCK_TOKENS 16
#define NO_PARENT    0xffffffff
#define SB_INVALID   -1
#define SB_FULL      -2
#define SB_RANDOM    -3
#define SB_PREFILL   1
#define SB_DECODE    2

// arena
#define A_BYTES      0
#define A_BLOCKS     8
#define A_SLOTS      12
#define A_LIMIT      16
#define A_STRIDE     20     // opaque KV bytes per token
#define A_PITCH      24     // logical pages per slot
#define A_NFREE      28
#define A_NODES      32     // excludes the implicit root
#define A_NODETOP    36     // first free node ID
#define A_NODEFREE   40
#define A_CURSOR     44
#define A_CLOCK      48
#define A_STACK      56     // u32[blocks]; this and every later field is a pointer
#define A_REFS       64
#define A_CACHEREFS  72
#define A_LASTUSED   80     // u64[blocks]
#define A_TOKENS     88     // u32[blocks][16]
#define A_KV         96     // byte[blocks][16][stride]
#define A_ROWS       104    // seq[slots]
#define A_TABLES     112    // u32[slots][pitch]
#define A_TREE       120    // radix[nodes+1], root = 0
#define ARENA_SIZE   128

// seq (one per slot)
#define SEQ_LEN      0
#define SEQ_ACTIVE   4
#define SEQ_PROMPT   8
#define SEQ_END      12
#define SEQ_VERSION  16
#define SEQ_SIZE     24

// radix (cache node)
#define R_PARENT     0
#define R_CHILD      4
#define R_NEXT       8
#define R_DEPTH      12
#define R_PHYS       16
#define R_USED       20
#define R_TOUCHED    24
#define RADIX_SIZE   32

// work (one planned row)
#define W_SLOT       0
#define W_KIND       4
#define W_POS        8
#define W_COUNT      12
#define W_VERSION    16
#define WORK_SIZE    24

// candidate (tree verification)
#define C_PARENT     0
#define C_TOKEN      4
#define C_SLOT       8
#define C_NEXTID     12
#define CAND_SIZE    16

// tree_draft
#define TD_NODES     0
#define TD_COUNT     8
#define TD_ROOTNEXT  12

// sample_draft
#define SD_P         0
#define SD_Q         8
#define SD_RANDOM    16
#define SD_NRANDOM   24
#define SD_VOCAB     28
#define SD_COUNT     32

// verdict
#define V_ACCEPTED   0
#define V_NEXTID     4
#define V_DRAWS      8

#endif
