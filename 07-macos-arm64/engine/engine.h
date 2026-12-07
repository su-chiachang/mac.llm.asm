// engine.h — shared layout of the model context _g_m (one global struct,
// base address in a register, fields by offset). All fields are 8 bytes.
#ifndef LLM_ASM_ENGINE_H
#define LLM_ASM_ENGINE_H

#include "../kernels/macros.h"

// --- .asmbin v1/v2 header (128 bytes, little endian) ---
#define H_MAGIC      0
#define H_VERSION    4
#define H_DIM        8
#define H_HIDDEN     12
#define H_NLAYERS    16
#define H_NHEADS     20
#define H_NKV        24
#define H_HEADDIM    28
#define H_VOCAB      32
#define H_MAXSEQ     36
#define H_EPS        40
#define H_THETA      44
#define H_EOS1       48
#define H_EOS2       52
#define H_HTMASK     56
#define H_FLAGS      60
#define H_OFF_TOK    64
#define H_OFF_EMBED  72
#define H_OFF_LAYERS 80
#define H_LSTRIDE    88
#define H_OFF_FNORM  96
#define H_FILESIZE   104
#define H_OFF_LMHEAD 112   // 0 = tied (logits use embed_tokens)

#define FLAG_TIED_EMB 1
#define FLAG_QK_NORM  2
#define FLAG_FP16     4
#define FLAG_Q4_LAYERS 8   // v4: Q4 layer projections (mask at H_Q4MASK)
#define FLAG_Q4_EMBED 16   // v4: tied embedding / LM head is Q4_0
#define FLAG_Q4K      32   // v4: the Q4 projections use Q4_K
#define H_Q4MASK     120   // v4 u32: bit i = projection q,k,v,o,gate,up,down is Q4 (0 = all)

// --- context _g_m ---
#define M_MM        0     // mmap base
#define M_SIZE      8     // file size
#define M_DIM       16
#define M_HID       24
#define M_NL        32
#define M_NH        40
#define M_NKV       48
#define M_HD        56
#define M_VOCAB     64
#define M_MAXSEQ    72
#define M_EPS       80    // f32
#define M_THETA     84    // f32
#define M_EOS1      88
#define M_EOS2      96
#define M_HTMASK    104
#define M_FP16      112
#define M_TOK       120   // ptr: tokenizer section
#define M_EMB       128   // ptr: embedding
#define M_LAYERS    136   // ptr: layer 0
#define M_LSTRIDE   144
#define M_FNORM     152   // ptr: final norm
#define M_QDIM      160
#define M_KVDIM     168
#define M_CTX       176   // context length (KV capacity)
#define M_EMB_RS    184   // embedding row stride (bytes)
// per-layer offsets relative to the layer base
#define M_L_QN      192
#define M_L_KN      200
#define M_L_PN      208
#define M_L_Q       216
#define M_L_K       224
#define M_L_V       232
#define M_L_O       240
#define M_L_G       248
#define M_L_U       256
#define M_L_D       264
// activation buffers
#define M_X         272
#define M_XB        280
#define M_XB2       288
#define M_Q         296
#define M_K         304
#define M_V         312
#define M_ATT       320
#define M_HB        328
#define M_HB2       336
#define M_LOGITS    344
#define M_SCORES    352   // n_heads x ctx f32
#define M_KC        360   // K cache [layer][kv_head][ctx][head_dim] f32
#define M_VC        368
#define M_INVF      376   // head_dim/2 f64
#define M_COS       384
#define M_SIN       392
// tokenizer tables
#define M_B2T       400   // u32[256] byte -> token
#define M_TOFFS     408   // u32[vocab+1]
#define M_TBYTES    416   // token bytes
#define M_HT        424   // {u64 key, u32 merged, u32 rank}[ht_mask+1]
#define M_SCALE     432   // f32 1/sqrt(head_dim)
#define M_KV_LBYTES 440   // bytes per layer in each cache
#define M_KV_HBYTES 448   // bytes per kv head in each cache (ctx * head_dim * 4)
// --gpu only
#define M_APART     456   // attention partials [GPU_BMAX][n_heads][GPU_NP][head_dim + 2] f32
// batched prefill activations, GPU_BMAX token rows each
#define M_BX        464   // [B][dim]
#define M_BXB       472   // [B][dim]
#define M_BXB2      480   // [B][max(q_dim, dim)]
#define M_BQ        488   // [B][q_dim]
#define M_BK        496   // [B][kv_dim]
#define M_BV        504   // [B][kv_dim]
#define M_BATT      512   // [B][q_dim]
#define M_BHB       520   // [B][hidden]
#define M_BHB2      528   // [B][hidden]
#define M_BCOS      536   // [B][head_dim/2]
#define M_BSIN      544   // [B][head_dim/2]
#define M_BIDS      552   // [B] u32 token ids
#define M_TOKS      560   // --gpu: 4 u32 token slots, pipelined decode (pos & 3)
#define M_HEAD      568   // ptr: LM head (= M_EMB when tied; Qwen3-8B: untied), row stride M_EMB_RS
#define M_Q4G       576   // Q4 projection groups: Q4G_QKV | Q4G_O | Q4G_GU | Q4G_DOWN (0 = all Q8_0)
#define M_Q4T       584   // weight type of the Q4 projections: 1 = Q4_0, 2 = Q4_K
#define M_Q4E       592   // 1 = embedding / tied LM head is Q4_0
// chat-template / special token ids (Qwen3 defaults; .asmbin v3 header)
#define M_T_EOT     600   // <|endoftext|>: first special id (tok_encode_special range start)
#define M_T_IMS     608   // <|im_start|>
#define M_T_IME     616   // <|im_end|>
#define M_T_USER    624
#define M_T_ASST    632
#define M_T_NL      640   // "\n"
#define M_T_NLNL    648   // "\n\n"
#define M_T_THINK   656   // <think>
#define M_T_THINKE  664   // </think>
#define M_NPICK     672   // sampleable ids: argmax / top-p over logits[0..npick) (v3: argmax_limit)
#define M_SPEC_END  680   // tok_encode_special: control spellings are ids [M_T_EOT, M_SPEC_END)
// Qwen3.5 (.asmbin v3: hybrid Gated DeltaNet + gated full attention; forward35.S)
#define M_ARCH35    688   // 1 = v3 Qwen3.5 file
#define M_LTAB      696   // ptr: layer descriptor table (136 B entries)
#define M_ROT       704   // rotary dims per head (64)
#define M_GATE      712   // output-gate rows of a full-attn W_proj (q_dim, or 0)
#define M_LINH      720   // DeltaNet heads (16; Hk == Hv)
#define M_LIND      728   // DeltaNet head dim (128; Dk == Dv)
#define M_CONVD     736   // conv channels = q|k|v = 3 * LINH * LIND (6144)
#define M_VALD      744   // value dim = LINH * LIND (2048)
#define M_DNS       752   // DeltaNet state [lin layer][head][LIND][LIND] f32
#define M_DNC       760   // conv history [lin layer][3][CONVD] f32
#define M_DNZ       768   // bytes of M_DNS + M_DNC (zeroed at pos 0)
#define M_P         776   // projection output: [q|k|v|gate], [qkv|z] or [gate|up] f32
#define M_AB        784   // a[LINH] | b[LINH] f32 (+ 1/sqrt(LIND) at +256)
#define M_ONES      792   // CONVD x 1.0f (SiLU through _silu_mul)
#define M_DNQS      800   // f32 q scale 1/sqrt(LIND)
#define M_SIZEOF    832
#define Q4G_QKV     1
#define Q4G_O       2
#define Q4G_GU      4
#define Q4G_DOWN    8

// GPU attention split (kernels/gpu.metal attn_part / attn_merge)
#define GPU_NP      16    // max parts per (token, head), decode
#ifndef GPU_NP_PF
#define GPU_NP_PF   4     // max parts per (token, head), batched prefill
#endif
#define GPU_AT      64    // part length granularity, batched prefill
#ifndef GPU_AT_DEC
#define GPU_AT_DEC  16    // part length granularity, decode (one token)
#endif
#define GPU_BMAX    128   // tokens per batched-prefill chunk
#define CPU_PB      32    // CPU batched-prefill chunk (= x86 PREFILL_BATCH; kernels/matmul.S)
#define GPU_PF_NS   8     // attn_prefill simdgroups per threadgroup (= NS in gpu.metal)

// Qwen3 chat template token ids
#define TOK_ENDOFTEXT  151643
#define TOK_IM_START   151644
#define TOK_IM_END     151645
#define TOK_USER       872
#define TOK_ASSISTANT  77091
#define TOK_NL         198
#define TOK_THINK      151667
#define TOK_THINK_END  151668
#define TOK_NLNL       271

// GM reg: reg = &_g_m
.macro GM reg
    ADDR    \reg, _g_m
.endm

#endif
